"""
Migration script to switch from old orchestrator to new adapter-based orchestrator.

Usage:
    python scripts/migrate_orchestrator.py [--backup] [--test]
"""

import argparse
import shutil
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def backup_file(file_path: Path) -> Path:
    """Create backup of file."""
    backup_path = file_path.with_suffix(file_path.suffix + '.backup')
    shutil.copy2(file_path, backup_path)
    logger.info(f"Created backup: {backup_path}")
    return backup_path


def migrate_orchestrator(backup: bool = True, test: bool = False):
    """
    Migrate to new adapter-based orchestrator.
    
    Args:
        backup: Create backup of old file
        test: Test mode (don't actually replace)
    """
    old_file = Path('orchestrator/orchestrator_service.py')
    new_file = Path('orchestrator/orchestrator_service_v2.py')
    
    if not old_file.exists():
        logger.error(f"Old orchestrator not found: {old_file}")
        return False
    
    if not new_file.exists():
        logger.error(f"New orchestrator not found: {new_file}")
        return False
    
    # Create backup
    if backup and not test:
        backup_file(old_file)
    
    if test:
        logger.info("TEST MODE: Would replace orchestrator_service.py with v2")
        logger.info(f"Old file: {old_file} ({old_file.stat().st_size} bytes)")
        logger.info(f"New file: {new_file} ({new_file.stat().st_size} bytes)")
        return True
    
    # Replace old with new
    logger.info("Replacing old orchestrator with new adapter-based version...")
    shutil.copy2(new_file, old_file)
    logger.info("✓ Orchestrator migrated successfully!")
    
    logger.info("\nNext steps:")
    logger.info("1. Test the API: python api/main.py")
    logger.info("2. Test the CLI: python cli/console.py")
    logger.info("3. If issues occur, restore backup: orchestrator_service.py.backup")
    
    return True


def rollback_migration():
    """Rollback to old orchestrator."""
    current_file = Path('orchestrator/orchestrator_service.py')
    backup_file_path = Path('orchestrator/orchestrator_service.py.backup')
    
    if not backup_file_path.exists():
        logger.error("No backup file found!")
        return False
    
    logger.info("Rolling back to old orchestrator...")
    shutil.copy2(backup_file_path, current_file)
    logger.info("✓ Rollback complete!")
    
    return True


def main():
    parser = argparse.ArgumentParser(description="Migrate to adapter-based orchestrator")
    parser.add_argument('--no-backup', action='store_true', help="Don't create backup")
    parser.add_argument('--test', action='store_true', help="Test mode (don't actually replace)")
    parser.add_argument('--rollback', action='store_true', help="Rollback to old version")
    
    args = parser.parse_args()
    
    if args.rollback:
        return 0 if rollback_migration() else 1
    else:
        backup = not args.no_backup
        return 0 if migrate_orchestrator(backup=backup, test=args.test) else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
