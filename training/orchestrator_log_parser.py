"""
Log parser for extracting orchestration training data.

Parses app.log to extract query→routing pairs for training.
"""

import re
import json
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, asdict
from collections import defaultdict

logger = logging.getLogger(__name__)


@dataclass
class RoutingEntry:
    """A single routing decision from logs."""
    query: str
    adapter: Optional[str]
    confidence: float
    tool: Optional[str] = None
    intent: Optional[str] = None
    
    def to_training_format(self) -> Dict:
        """Convert to training data format."""
        # Determine the target class
        if self.tool:
            target_class = "tool_use"
            intent = "tool_use"
        elif self.adapter and self.adapter.lower() != 'none':
            target_class = self.adapter.lower()
            intent = self.adapter.lower()
        else:
            target_class = "conversation"
            intent = "conversation"
        
        output = {
            "intent": intent,
            "adapter": target_class,
            "confidence": self.confidence,
        }
        
        return {
            "instruction": "Route this user request to the appropriate specialist model",
            "input": self.query,
            "output": json.dumps(output),
            "label": target_class
        }


class LogParser:
    """
    Parse orchestration logs to extract training data.
    
    Supports patterns:
    - Chat request: <query>
    - Selected adapter '<adapter>' with confidence <score>
    - Calling tool: <tool>
    """
    
    # Regex patterns for log parsing
    PATTERNS = {
        'chat_request': re.compile(
            r'Chat request:\s*(.+?)(?:\.\.\.|$)',
            re.IGNORECASE
        ),
        'adapter_selection': re.compile(
            r"Selected adapter '(\w+|None)' with confidence ([\d.]+)",
            re.IGNORECASE
        ),
        'tool_call': re.compile(
            r'Calling tool:\s*(\w+)',
            re.IGNORECASE
        ),
        'fallback_routing': re.compile(
            r'Fallback routing decision:\s*model=(\w+)',
            re.IGNORECASE
        ),
        'timestamp': re.compile(
            r'^(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})'
        ),
    }
    
    # Valid adapter/class names
    VALID_CLASSES = {
        'code', 'summary', 'math', 'knowledge', 'vision', 'ocr',
        'conversation', 'tool_use', 'greeting', 'none'
    }
    
    def __init__(self, log_file: str):
        """
        Initialize log parser.
        
        Args:
            log_file: Path to log file
        """
        self.log_file = Path(log_file)
        if not self.log_file.exists():
            raise FileNotFoundError(f"Log file not found: {log_file}")
    
    def parse(self, min_confidence: float = 0.0) -> List[RoutingEntry]:
        """
        Parse log file and extract routing entries.
        
        Args:
            min_confidence: Minimum confidence threshold
            
        Returns:
            List of RoutingEntry objects
        """
        entries = []
        current_query = None
        
        with open(self.log_file, 'r', encoding='utf-8', errors='ignore') as f:
            lines = f.readlines()
        
        logger.info(f"Parsing {len(lines)} lines from {self.log_file}")
        
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            
            # Skip empty lines
            if not line:
                i += 1
                continue
            
            # Remove ANSI color codes
            line = re.sub(r'\x1b\[[0-9;]*m', '', line)
            
            # Check for chat request
            chat_match = self.PATTERNS['chat_request'].search(line)
            if chat_match:
                current_query = chat_match.group(1).strip()
                # Clean up query
                current_query = current_query.rstrip('.')
                i += 1
                continue
            
            # Check for adapter selection (must have a current query)
            if current_query:
                adapter_match = self.PATTERNS['adapter_selection'].search(line)
                if adapter_match:
                    adapter = adapter_match.group(1)
                    confidence = float(adapter_match.group(2))
                    
                    if confidence >= min_confidence:
                        entry = RoutingEntry(
                            query=current_query,
                            adapter=adapter if adapter.lower() != 'none' else None,
                            confidence=confidence
                        )
                        entries.append(entry)
                    
                    current_query = None
                    i += 1
                    continue
                
                # Check for tool call
                tool_match = self.PATTERNS['tool_call'].search(line)
                if tool_match:
                    tool = tool_match.group(1)
                    
                    entry = RoutingEntry(
                        query=current_query,
                        adapter=None,
                        confidence=1.0,
                        tool=tool
                    )
                    entries.append(entry)
                    
                    current_query = None
                    i += 1
                    continue
            
            i += 1
        
        logger.info(f"Extracted {len(entries)} routing entries")
        return entries
    
    def deduplicate(self, entries: List[RoutingEntry]) -> List[RoutingEntry]:
        """
        Remove duplicate queries, keeping highest confidence.
        
        Args:
            entries: List of RoutingEntry objects
            
        Returns:
            Deduplicated list
        """
        seen = {}
        for entry in entries:
            key = entry.query.lower().strip()
            if key not in seen or entry.confidence > seen[key].confidence:
                seen[key] = entry
        
        result = list(seen.values())
        logger.info(f"Deduplicated {len(entries)} → {len(result)} entries")
        return result
    
    def to_training_data(
        self,
        entries: List[RoutingEntry],
        output_file: Optional[str] = None
    ) -> List[Dict]:
        """
        Convert entries to training data format.
        
        Args:
            entries: List of RoutingEntry objects
            output_file: Optional path to save JSONL file
            
        Returns:
            List of training data dictionaries
        """
        training_data = [entry.to_training_format() for entry in entries]
        
        if output_file:
            output_path = Path(output_file)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, 'w', encoding='utf-8') as f:
                for item in training_data:
                    f.write(json.dumps(item) + '\n')
            
            logger.info(f"Saved {len(training_data)} entries to {output_file}")
        
        return training_data
    
    def get_class_distribution(self, entries: List[RoutingEntry]) -> Dict[str, int]:
        """Get distribution of classes in entries."""
        distribution = defaultdict(int)
        for entry in entries:
            data = entry.to_training_format()
            distribution[data['label']] += 1
        return dict(distribution)


def main():
    """Test log parser."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Parse orchestration logs")
    parser.add_argument('--log-file', type=str, default='logs/app.log',
                       help='Path to log file')
    parser.add_argument('--output', type=str, 
                       default='training/datasets/orchestrator_from_logs.jsonl',
                       help='Output JSONL file')
    parser.add_argument('--min-confidence', type=float, default=0.0,
                       help='Minimum confidence threshold')
    parser.add_argument('--deduplicate', action='store_true', default=True,
                       help='Remove duplicate queries')
    
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    
    log_parser = LogParser(args.log_file)
    entries = log_parser.parse(min_confidence=args.min_confidence)
    
    if args.deduplicate:
        entries = log_parser.deduplicate(entries)
    
    # Show class distribution
    dist = log_parser.get_class_distribution(entries)
    print("\nClass distribution:")
    for cls, count in sorted(dist.items(), key=lambda x: -x[1]):
        print(f"  {cls}: {count}")
    
    # Save training data
    log_parser.to_training_data(entries, args.output)
    print(f"\nSaved to: {args.output}")


if __name__ == "__main__":
    main()
