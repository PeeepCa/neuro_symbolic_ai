"""
Enhanced Catalog scraper for Symboliq Optician.
Uses Playwright for infinite scroll and Vision AI for color detection.
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import random
import asyncio
import concurrent.futures
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from mcp_server.optician.catalog_reader import CatalogReader
from utils.logging import get_logger

logger = get_logger(__name__)

class CatalogScraper(CatalogReader):
    """Scrapes glasses catalog from website with enhanced features."""
    
    BASE_URL = "https://doctoroptic.cz/katalog-bryli/"
    USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    
    # Color detection patterns
    COLOR_PATTERNS = {
        'black': ['c1', 'black', 'noir', 'cerna', 'černá'],
        'brown': ['c2', 'brown', 'havana', 'tortoise', 'hneda', 'hnědá'],
        'gold': ['c3', 'gold', 'zlata', 'zlatá'],
        'silver': ['c4', 'silver', 'grey', 'gray', 'stribrna', 'stříbrná', 'seda', 'šedá'],
        'blue': ['c5', 'blue', 'navy', 'modra', 'modrá'],
        'green': ['green', 'zelena', 'zelená'],
        'red': ['red', 'cervena', 'červená', 'burgundy'],
        'pink': ['pink', 'rose', 'ruzova', 'růžová'],
        'purple': ['purple', 'violet', 'fialova', 'fialová'],
        'transparent': ['crystal', 'clear', 'transparent', 'pruhledna', 'průhledná'],
    }
    
    def __init__(self, data_dir: str = "mcp_server/optician/data"):
        super().__init__(data_dir)
        self.images_dir = self.data_dir / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        
    def scrape_basic(self, limit: int = 500) -> dict:
        """
        Scrape website using Playwright to get basic data + images.
        Does NOT use Vision AI. Fast.
        """
        try:
            logger.info("Starting basic catalog scrape with Playwright...")
            
            # Run async scraper
            def run_async_scraper():
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                try:
                    return loop.run_until_complete(self._async_scrape(limit))
                finally:
                    loop.close()
            
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(run_async_scraper)
                html_content, loaded_count = future.result(timeout=300)
            
            # Parse with BeautifulSoup
            soup = BeautifulSoup(html_content, 'html.parser')
            product_elements = soup.select('.product-item')
            logger.info(f"Found {len(product_elements)} total products")
            
            products = []
            count = 0
            
            for el in product_elements:
                if count >= limit:
                    break
                    
                try:
                    name_el = el.select_one('.product-title')
                    price_el = el.select_one('.product-price .saleprice') or el.select_one('.product-price .price') or el.select_one('.product-price')
                    img_el = el.select_one('.product-image img')
                    link_el = el.select_one('.fullboxlink') or el.select_one('a')
                    
                    if not (name_el and img_el):
                        continue
                        
                    name = name_el.get_text(strip=True)
                    price = price_el.get_text(strip=True) if price_el else "Unknown"
                    price = price.replace('\xa0', ' ').replace('&nbsp;', ' ')
                    
                    image_url = img_el.get('src') or img_el.get('data-src')
                    product_url = link_el.get('href') if link_el else ""
                    
                    img_filename = f"glass_{count:03d}.jpg" 
                    local_img_path = self.images_dir / img_filename
                    
                    if image_url and image_url.startswith('http'):
                        self._download_image(image_url, local_img_path)
                        
                        style = self._infer_style(name)
                        color = self._infer_color(name, image_url)
                        gender = self._infer_gender(name, color)
                        
                        products.append({
                            "id": f"g_{count:03d}",
                            "name": name,
                            "price": price,
                            "style": style,
                            "color": color,
                            "gender": gender,
                            "product_url": product_url,
                            "image_url": image_url,
                            "local_image_path": str(local_img_path)
                        })
                        
                        count += 1
                        if count % 20 == 0:
                            logger.info(f"Processed {count} items...")
                        time.sleep(random.uniform(0.1, 0.3))
                        
                except Exception as e:
                    logger.warning(f"Error parsing product: {e}")
                    continue
            
            if products:
                df = pd.DataFrame(products)
                df.to_csv(self.catalog_path, index=False)
                logger.info(f"Saved {len(products)} products to {self.catalog_path}")
                
            return {
                "success": True,
                "items_found": len(product_elements),
                "items_processed": len(products),
                "catalog_path": str(self.catalog_path)
            }
            
        except Exception as e:
            logger.error(f"Catalog scrape failed: {e}")
            raise

    def enrich_data(self, limit: int = 0, delay: float = 1.0, vision_runtime=None) -> dict:
        """
        Enrich existing catalog using Vision AI.
        Slow but accurate. Runs on existing CSV.
        
        Args:
            limit: Max items to process
            delay: Sleep between items
            vision_runtime: Optional LlamaCppRuntime instance for offline inference
        """
        if not self.catalog_path.exists():
            return {"success": False, "error": "Catalog not found. Run scrape first."}
            
        # Store runtime for helper method
        self.vision_runtime = vision_runtime
            
        try:
            df = pd.read_csv(self.catalog_path)
            df = df.fillna("")
            total = len(df)
            limit = limit if limit > 0 else total
            updated_count = 0
            
            logger.info(f"Enriching {limit} items with Vision AI...")
            
            for idx, row in df.iterrows():
                if idx >= limit:
                    break
                    
                image_path = row.get('local_image_path', '')
                if not Path(image_path).exists():
                    continue
                    
                name = row.get('name', 'Unknown')
                logger.debug(f"[{idx}] Analzying {name}...")
                
                try:
                    ai_style, ai_color = self._analyze_visual_features(image_path)
                    
                    if ai_style:
                        df.at[idx, 'style'] = ai_style
                        updated_count += 1
                    if ai_color:
                        df.at[idx, 'color'] = ai_color
                except Exception as e:
                    logger.warning(f"Vision AI failed for {name}: {e}")
                    
                time.sleep(delay)
                
                if (idx + 1) % 10 == 0:
                    df.to_csv(self.catalog_path, index=False)
                    logger.info(f"Enrichment progress: {idx + 1}/{limit}")
            
            df.to_csv(self.catalog_path, index=False)
            logger.info("Enrichment complete.")
            
            return {"success": True, "updated": updated_count}
            
        except Exception as e:
            logger.error(f"Enrichment failed: {e}")
            raise

    def refresh_catalog(self, limit: int = 500, use_vision_ai: bool = False) -> dict:
        """Wrapper for backward compatibility."""
        result = self.scrape_basic(limit)
        if use_vision_ai and result['success']:
            self.enrich_data(limit=limit)
        return result
    
    async def _async_scrape(self, limit: int) -> tuple:
        """Async scraper using Playwright."""
        from playwright.async_api import async_playwright
        
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            page = await browser.new_page()
            await page.set_extra_http_headers({"User-Agent": self.USER_AGENT})
            
            logger.info(f"Loading {self.BASE_URL}...")
            await page.goto(self.BASE_URL, wait_until="domcontentloaded")
            await asyncio.sleep(2) # Initial settle
            
            logger.info("Scrolling to load all products...")
            prev_product_count = 0
            scroll_attempts = 0
            no_change_count = 0
            max_scroll_attempts = 100
            
            # Initial count
            product_elements = await page.query_selector_all('.fullboxlink')
            prev_product_count = len(product_elements)
            logger.info(f"Initial load: {prev_product_count} products")
            
            while scroll_attempts < max_scroll_attempts and prev_product_count < limit:
                # Scroll to slightly above bottom to trigger lazy load (sometimes bottom is obscured)
                await page.evaluate("""
                    window.scrollTo(0, document.body.scrollHeight - 200);
                    setTimeout(() => {
                        window.scrollTo(0, document.body.scrollHeight);
                    }, 500);
                """)
                
                # Wait longer for AJAX
                logger.info("Waiting for lazy load...")
                await asyncio.sleep(4.0) 
                
                # Check new count
                product_elements = await page.query_selector_all('.fullboxlink')
                current_count = len(product_elements)
                logger.info(f"Current count: {current_count}")
                
                if current_count >= limit:
                    logger.info("Limit reached.")
                    break
                    
                if current_count == prev_product_count:
                    no_change_count += 1
                    logger.info(f"No new items loaded (attempt {no_change_count}/3)")
                    if no_change_count >= 3:
                        logger.info("Stopping: No new items after 3 tries.")
                        break
                else:
                    no_change_count = 0
                    prev_product_count = current_count
                
                scroll_attempts += 1
            
            html_content = await page.content()
            await browser.close()
            
        return html_content, prev_product_count



    def _download_image(self, url: str, path: Path):
        """Download image to path."""
        try:
            if path.exists():
                return
            resp = requests.get(url, headers={"User-Agent": self.USER_AGENT}, timeout=10)
            if resp.status_code == 200:
                with open(path, 'wb') as f:
                    f.write(resp.content)
        except Exception:
            pass

    def _infer_style(self, name: str) -> str:
        """Guess frame style from product name."""
        name_lower = name.lower()
        if 'pilot' in name_lower or 'aviator' in name_lower:
            return 'Aviator'
        elif 'round' in name_lower or 'kulat' in name_lower:
            return 'Round'
        elif 'square' in name_lower or 'hranat' in name_lower:
            return 'Square'
        elif 'cat' in name_lower or 'koc' in name_lower:
            return 'Cat Eye'
        elif 'rect' in name_lower or 'obd' in name_lower:
            return 'Rectangular'
        elif 'wayfarer' in name_lower:
            return 'Wayfarer'
        elif 'clubmaster' in name_lower:
            return 'Clubmaster'
        else:
            return 'Classic'

    def _infer_color(self, name: str, image_url: str = "") -> str:
        """Infer color from name and URL patterns."""
        combined = (name + " " + image_url).lower()
        for color, patterns in self.COLOR_PATTERNS.items():
            for pattern in patterns:
                if pattern in combined:
                    return color
        return 'unknown'
    
    def _infer_gender(self, name: str, color: str) -> str:
        """Infer gender appropriateness based on name/color."""
        name_lower = name.lower()
        if any(w in name_lower for w in ['women', 'lady', 'dame', 'dámské', 'žen']):
            return 'feminine'
        if any(w in name_lower for w in ['men', 'herren', 'pánské', 'muž']):
            return 'masculine'
        if color in ['pink', 'purple', 'rose', 'coral']:
            return 'feminine'
        return 'unisex'
    
    
    def _analyze_visual_features(self, image_path: str) -> Tuple[Optional[str], Optional[str]]:
        """
        Use Vision AI to detect both style and color in a single request.
        Returns: (style, color)
        """
        prompt = (
            "Analyze these glasses. "
            "1. Classify the shape (Options: Round, Square, Rectangular, Cat Eye, Aviator, Browline, Wayfarer, Clubmaster, Oval). "
            "2. Identify the main frame color. "
            "Format the answer exactly like this: 'Shape: [Shape], Color: [Color]'."
        )

        description = ""

        try:
            # 1. Try Offline Runtime (Function Calling / Direct Inference)
            if hasattr(self, 'vision_runtime') and self.vision_runtime:
                logger.debug(f"Using Offline Vision Runtime for {image_path}")
                result = self.vision_runtime.infer_vision(
                    image_path=image_path,
                    prompt=prompt,
                    max_tokens=128
                )
                if result.get('error'):
                    logger.warning(f"Offline Vision Error: {result['error']}")
                else:
                    description = result.get('text', '').strip()

            # 2. Fallback to HTTP API (if no runtime provided or runtime failed?)
            # Actually, if runtime provided, we rely on it. If not, use HTTP.
            elif not hasattr(self, 'vision_runtime') or not self.vision_runtime:
                with open(image_path, 'rb') as f:
                    files = {'file': f}
                    resp = requests.post(
                        'http://localhost:8000/vision/describe',
                        files=files,
                        data={'prompt': prompt},
                        timeout=120
                    )
                
                if resp.status_code == 200:
                    result = resp.json()
                    description = result.get('description', '').strip()
            
            if description:
                logger.info(f"Vision AI Raw Output for {image_path}: '{description}'")
                
                detected_style = None
                detected_color = None
                
                # Parse output
                # Expected: "Shape: Round, Color: Black"
                lower_desc = description.lower()
                
                # 1. Parse Style
                valid_styles = ['Round', 'Square', 'Rectangular', 'Cat Eye', 'Aviator', 'Browline', 'Wayfarer', 'Clubmaster', 'Oval']
                for s in valid_styles:
                    if s.lower() in lower_desc:
                        detected_style = s
                        break
                        
                # 2. Parse Color
                color_words = ['black', 'brown', 'gold', 'silver', 'grey', 'gray', 'blue', 'navy', 
                              'green', 'red', 'pink', 'purple', 'transparent', 'clear', 'tortoise']
                for c in color_words:
                    if c in lower_desc:
                        detected_color = c
                        break
                        
                return detected_style, detected_color
                
        except Exception as e:
            logger.error(f"Vision AI analysis failed: {e}")
            
        return None, None
