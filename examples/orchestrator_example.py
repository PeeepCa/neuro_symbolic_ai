"""Example: Using the orchestrator to process various requests."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from orchestrator.orchestrator_service import OrchestratorService
from utils.logging import setup_logging

# Setup logging
setup_logging(level="INFO")

# Initialize orchestrator
print("Initializing orchestrator...")
orchestrator = OrchestratorService()

# Example requests
examples = [
    "Summarize the benefits of renewable energy in 3 sentences",
    "Write a Python function to calculate fibonacci numbers",
    "Solve: 3x + 7 = 22",
    "What is 15% of 240?",
]

print("\n" + "="*80)
print("ORCHESTRATOR EXAMPLES")
print("="*80 + "\n")

for i, query in enumerate(examples, 1):
    print(f"\n{'─'*80}")
    print(f"Example {i}: {query}")
    print('─'*80)
    
    # Execute query
    result = orchestrator.execute(query)
    
    # Display result
    if result.get('success'):
        print(f"\n✓ Intent: {result.get('intent')}")
        print(f"✓ Model: {result.get('model')}")
        print(f"\nResult:")
        print(result.get('result'))
    else:
        print(f"\n✗ Error: {result.get('error')}")
    
    print()

print("\n" + "="*80)
print("Examples complete!")
print("="*80)
