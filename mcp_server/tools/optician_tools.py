"""
MCP tools for the Symboliq Optician plugin.
"""

from typing import Dict, Any, List, Optional
import requests
import json
from pathlib import Path
import mimetypes
from mcp_server.server import mcp_tool, mcp_resource
from mcp_server.optician.face_analyzer import FaceAnalyzer
from mcp_server.optician.virtual_tryon import VirtualTryOn
from mcp_server.optician.scraper import CatalogScraper
from utils.logging import get_logger

logger = get_logger(__name__)

# Lazy singleton storage
_tryon = None
_scraper = None
_last_recommendations = [] # Store last recommended items for easy "try on the first one" flows

def get_analyzer() -> FaceAnalyzer:
    global _analyzer
    if _analyzer is None:
        _analyzer = FaceAnalyzer()
    return _analyzer

def get_tryon() -> VirtualTryOn:
    global _tryon
    if _tryon is None:
        _tryon = VirtualTryOn()
    return _tryon

@mcp_resource(scheme="optician")
def handle_optician_resource(uri: str) -> tuple[bytes, str]:
    """
    Handle optician:// URIs.
    Format: optician://tryon/{filename}
    """
    try:
        if "://" not in uri:
            raise ValueError(f"Invalid URI: {uri}")
            
        path_part = uri.split("://")[1]
        
        if path_part.startswith("tryon/"):
            filename = path_part.replace("tryon/", "")
            tryon = get_tryon()
            file_path = tryon.output_dir / filename
            
            if not file_path.exists():
                raise FileNotFoundError(f"Resource not found: {uri}")
                
            with open(file_path, "rb") as f:
                content = f.read()
                
            mime_type, _ = mimetypes.guess_type(file_path)
            return content, mime_type or "application/octet-stream"
            
        raise ValueError(f"Unknown resource path: {path_part}")
    except Exception as e:
        logger.error(f"Error serving resource {uri}: {e}")
        raise

def get_scraper() -> CatalogScraper:
    global _scraper
    if _scraper is None:
        _scraper = CatalogScraper()
    return _scraper

def query_ai_stylist(face_data: dict, catalog: List[dict]) -> str:
    """Generate recommendations using heuristics with color/gender awareness."""
    try:
        shape = face_data.get('shape', 'Unknown')
        # Extract best styles from technical analysis
        rec_data = face_data.get('recommendations', {})
        best_styles = rec_data.get('best_styles', ['Rectangular']) if isinstance(rec_data, dict) else ['Rectangular']
        
        # Color preferences (neutral/masculine preferred for default)
        PREFERRED_COLORS = ['black', 'brown', 'grey', 'gray', 'silver', 'gold', 'tortoise', 'havana', 'navy', 'blue', 'green']
        AVOID_COLORS = ['pink', 'rose', 'purple', 'coral']
        
        def score_item(item):
            """Score items: higher is better."""
            if item is None:
                return -999
            
            score = 0
            
            # Use catalog's color field if available
            item_color = (item.get('color') or '').lower()
            item_gender = (item.get('gender') or 'unisex').lower()
            item_style = (item.get('style') or '').lower()
            item_name = (item.get('name') or '').lower()
            
            # Boost preferred colors
            if item_color in PREFERRED_COLORS:
                score += 15
            elif item_color == 'unknown':
                # Fallback: check name for color hints
                for color in PREFERRED_COLORS:
                    if color in item_name:
                        score += 10
                        break
            
            # Penalize feminine colors (for default recommendations)
            if item_color in AVOID_COLORS:
                score -= 25
                
            # Penalize feminine-tagged items
            if item_gender == 'feminine':
                score -= 20
            elif item_gender == 'unisex':
                score += 5
            elif item_gender == 'masculine':
                score += 10
            
            # Boost style matches
            for s in best_styles:
                s_lower = s.lower()
                if s_lower == 'any':
                    score += 3
                elif s_lower in item_style or s_lower in item_name:
                    score += 8
            
            return score
        
        # Filter and score catalog
        valid_items = [item for item in catalog if item]
        scored_items = [(item, score_item(item)) for item in valid_items]
        
        # Sort by score
        scored_items.sort(key=lambda x: x[1], reverse=True)
        # [CHANGED] Limit increased to 5
        selection = [item for item, score in scored_items[:5]]
        
        # Fallback if nothing found
        if not selection:
            selection = catalog[:5]
            
        # [NEW] Save to history for try-on context
        global _last_recommendations
        _last_recommendations = selection
        
        # Generate Text
        response = f"**AI Stylist Analysis** 🧐\n\n"
        response += f"I've detected a **{shape}** face shape. "
        response += f"To balance your features, I recommend **{', '.join(best_styles)}** frames.\n\n"
        response += "**Top Recommendations:**\n"
        
        import random
        reasons = [
            "This frame adds structure to your features.",
            "A classic choice that balances your face proportions.",
            "These provide a nice contrast to your face shape.",
            "A modern style that highlights your eyes."
        ]
        
        for i, item in enumerate(selection):
            if item is None:
                continue
            reason = reasons[i % len(reasons)]
            name = item.get('name') or 'Unknown Frame'
            gid = item.get('id') or 'N/A'
            style = item.get('style') or 'Classic'
            color = item.get('color') or ''
            color_text = f" | Color: {color.title()}" if color and color != 'unknown' else ""
            response += f"{i+1}. **{name}** (ID: {gid})\n"
            response += f"   *Why:* {reason} Style: {style}{color_text}.\n\n"
            
        return response
            
    except Exception as e:
        logger.error(f"AI Stylist Error: {e}")
        return f"Based on your {face_data.get('shape')} face, I recommend Rectangular or Square frames."

@mcp_tool(name="analyze_user_face")
def analyze_user_face(image_path: str) -> dict:
    """
    Analyze face shape from an image and recommend glasses styles.
    
    Args:
        image_path: Absolute path to the user's face photo
        
    Returns:
        Dictionary with face shape, ratios, and recommended styles
    """
    try:
        analyzer = get_analyzer()
        result = analyzer.analyze_image(image_path)
        
        # [NEW] AI Stylist Integration
        scraper = get_scraper()
        catalog = scraper.get_catalog()
        
        ai_recommendations = "AI Stylist unavailable (Catalog empty)."
        if catalog:
            ai_recommendations = query_ai_stylist(result, catalog)
        
        # Filter out large landmark data for the LLM response to save tokens
        # Keep only shape info and recommendations
        llm_response = {
            "shape": result["shape"],
            "ratios": result["ratios"],
            "recommendations": ai_recommendations, # [CHANGED] AI Generated Text
            "technical_recommendations": result["recommendations"], # Keep raw logic as backup
            "image_dims": result["image_dims"]
        }
        return llm_response
        
    except Exception as e:
        logger.error(f"Error in analyze_user_face: {e}")
        return {"error": str(e)}

def _resolve_ordinal(text: str) -> Optional[int]:
    """Resolve ordinal text (first, 2nd) to zero-based index."""
    if not text: return None
    text = text.lower()
    
    # Map ordinals and numbers to indices
    mapping = {
        'first': 0, '1st': 0, 'one': 0, '1': 0,
        'second': 1, '2nd': 1, 'two': 1, '2': 1,
        'third': 2, '3rd': 2, 'three': 2, '3': 2,
        'fourth': 3, '4th': 3, 'four': 3, '4': 3,
        'fifth': 4, '5th': 4, 'five': 4, '5': 4
    }
    
    # Check words
    for word in text.split():
        # Clean punctuation
        word = word.strip(".,!?")
        if word in mapping:
            return mapping[word]
            
    return None


@mcp_tool(name="try_on_glasses")
def try_on_glasses(face_image_path: str, glasses_id: str = None, glasses_name: str = None, query: str = None) -> dict:
    """
    Overlay glasses onto a face photo. Supports "try on the third one" via query param.
    """
    try:
        scraper = get_scraper()
        analyzer = get_analyzer()
        tryon = get_tryon()
        
        # 1. Find the glasses image
        catalog = scraper.get_catalog()
        selected_glasses = None
        
        # [NEW] Check for ordinal selection first if query is provided
        if query:
            # Check if user meant "first one", "option 2", etc.
            idx = _resolve_ordinal(query)
            if idx is not None:
                if 0 <= idx < len(_last_recommendations):
                    selected_glasses = _last_recommendations[idx]
                    logger.info(f"Selected recommendation #{idx+1}: {selected_glasses.get('name')}")
                else:
                    return {"error": f"You asked for option #{idx+1}, but I only have {len(_last_recommendations)} recommendations in memory."}

        # Fallbacks to specific ID/Name if ordinal match failed or wasn't requested
        if not selected_glasses:
            if glasses_id:
                for item in catalog:
                    if item.get('id') == glasses_id:
                        selected_glasses = item
                        break
            elif glasses_name:
                # Simple substring search
                glasses_name = glasses_name.lower()
                for item in catalog:
                    if glasses_name in item.get('name', '').lower():
                        selected_glasses = item
                        break
        
        if not selected_glasses:
            # Fallback to defaults (Rectangular/Black) if possible, otherwise first item
            if catalog:
                defaults = [item for item in catalog if 'rect' in item.get('name','').lower() or 'black' in item.get('name','').lower()]
                selected_glasses = defaults[0] if defaults else catalog[0]
            else:
                return {"error": "Catalog is empty. Run refresh_glasses_catalog first."}
        
        glasses_path = selected_glasses.get('local_image_path')
        if not glasses_path:
            return {"error": f"No local image found for glasses: {selected_glasses.get('name')}"}

        # 2. Get landmarks required for placement
        # We re-analyze here to get fresh landmarks for the specific image
        analysis = analyzer.analyze_image(face_image_path)
        landmarks = analysis["landmarks"]
        
        # 3. Generate Overlay
        result = tryon.overlay_glasses(face_image_path, glasses_path, landmarks)
        
        # 4. Return result with Markdown for chat
        # [UPDATED] Use generic resource URI via main API
        
        resource_uri = f"optician://tryon/{result['filename']}"
        # The frontend/LLM expects a HTTP URL for rendering
        # We point to the generic resource endpoint
        image_url = f"http://localhost:8000/mcp/resource?uri={resource_uri}"
        
        markdown = f"![Virtual Try-On Result]({image_url})"
        
        return {
            "success": True,
            "glasses_name": selected_glasses.get('name'),
            "image_url": image_url,
            "markdown": markdown,
            "filename": result["filename"]
        }

    except Exception as e:
        logger.error(f"Error in try_on_glasses: {e}")
        return {"error": str(e)}


@mcp_tool(name="get_glasses_recommendations")
def get_glasses_recommendations(shape: str, limit: int = 5) -> List[dict]:
    """
    Get glasses recommendations for a face shape from the catalog.
    
    Args:
        shape: Face shape (Square, Round, Heart, Oval)
        limit: Max number of items to return
        
    Returns:
        List of recommended glasses
    """
    try:
        scraper = get_scraper()
        analyzer = get_analyzer()
        
        catalog = scraper.get_catalog()
        if not catalog:
            return [{"error": "Catalog empty"}]
            
        # Get recommended styles for this shape
        recommendations = analyzer._get_recommendations(shape)
        best_styles = [s.lower() for s in recommendations["best_styles"]]
        
        # Filter catalog
        matches = []
        for item in catalog:
            item_style = item.get('style', 'Oval').lower()
            
            # Check if style matches or if 'Any' is recommended
            if 'any' in best_styles or item_style in best_styles:
                matches.append(item)
                
        # Return top N matches
        return matches[:limit]
    except Exception as e:
        logger.error(f"Error in get_glasses_recommendations: {e}")
        return [{"error": str(e)}]


@mcp_tool(name="search_glasses_catalog")
def search_glasses_catalog(query: str, limit: int = 10) -> List[dict]:
    """
    Search the glasses catalog by name.
    
    Args:
        query: Search query string
        limit: Max results
        
    Returns:
        List of matching glasses
    """
    try:
        scraper = get_scraper()
        
        catalog = scraper.get_catalog()
        query = query.lower()
        
        matches = []
        for item in catalog:
            if query in item.get('name', '').lower():
                matches.append(item)
                
        return matches[:limit]
    except Exception as e:
        logger.error(f"Error in search_glasses_catalog: {e}")
        return [{"error": str(e)}]


@mcp_tool(name="refresh_glasses_catalog")
def refresh_glasses_catalog(limit: int = 20) -> dict:
    """
    Scrape and refresh the glasses catalog from doctoroptic.cz.
    
    Args:
        limit: Max items to scrape
        
    Returns:
        Scraping statistics
    """
    try:
        scraper = get_scraper()
        return scraper.refresh_catalog(limit=limit)
    except Exception as e:
        logger.error(f"Error in refresh_glasses_catalog: {e}")
        return {"error": str(e)}
