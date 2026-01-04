#!/usr/bin/env python3
"""
Catalog Manager CLI

Unified tool for Symboliq Optician data management.
Separates heavy scraping/AI tasks from the API server.

Usage:
    python catalog_manager.py scrape [--limit N]
    python catalog_manager.py enrich [--limit N] [--delay N]
    python catalog_manager.py full   [--limit N]
"""

import sys
import os
import argparse
import logging
import yaml
from pathlib import Path

# Add project root to path
sys.path.append(os.getcwd())

from mcp_server.optician.scraper import CatalogScraper
from runtime.runtime_llamacpp import LlamaCppRuntime
from utils.logging import get_logger

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("catalog_manager")

def main():
    parser = argparse.ArgumentParser(description="Symboliq Optician Catalog Manager")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Scrape Command
    scrape_parser = subparsers.add_parser("scrape", help="Scrape basic data (Fast)")
    scrape_parser.add_argument("--limit", type=int, default=500, help="Max items")

    # Enrich Command
    enrich_parser = subparsers.add_parser("enrich", help="Enrich with Vision AI (Slow)")
    enrich_parser.add_argument("--limit", type=int, default=0, help="Max items (0=all)")
    enrich_parser.add_argument("--delay", type=float, default=1.0, help="Delay (sec)")

    # Full Command
    full_parser = subparsers.add_parser("full", help="Scrape + Enrich")
    full_parser.add_argument("--limit", type=int, default=500, help="Max items")

    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)

    scraper = CatalogScraper()
    
    if args.command == "scrape":
        logger.info(f"Starting basic scrape (limit={args.limit})...")
        scraper.scrape_basic(limit=args.limit)
        
    elif args.command == "enrich":
        logger.info(f"Starting enrichment (limit={args.limit})...")
        
        # Initialize Offline Runtime
        logger.info("Initializing local Vision AI model (Offline Mode)...")
        try:
            with open("configs/runtime.yaml", "r") as f:
                full_config = yaml.safe_load(f)
            
            # Use Apple Silicon defaults for Mac user
            runtime_config = full_config.get('apple_silicon', {})
            # Ensure multi-model config is present for Vision adapter
            runtime_config['multi_model'] = full_config.get('multi_model', {})
            
            runtime = LlamaCppRuntime(runtime_config)
            
            scraper.enrich_data(limit=args.limit, delay=args.delay, vision_runtime=runtime)
            
            # Cleanup
            runtime.close()
            
        except Exception as e:
            logger.error(f"Failed to initialize offline runtime: {e}")
            sys.exit(1)
        
    elif args.command == "full":
        logger.info("Starting full catalog refresh...")
        res = scraper.scrape_basic(limit=args.limit)
        if res.get('success'):
            scraper.enrich_data(limit=args.limit)

if __name__ == "__main__":
    main()
