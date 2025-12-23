"""
Train custom orchestrator classifier from scratch.

Trains a lightweight text classifier on log data for fast routing decisions.
Optimized for macOS with MPS acceleration.

Usage:
    # Parse logs only (no PyTorch required)
    python3 training/train_orchestrator_from_logs.py --step parse-logs
    
    # Train model (requires PyTorch)
    python3 training/train_orchestrator_from_logs.py --step train
    
    # All steps
    python3 training/train_orchestrator_from_logs.py --step all
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

logger = logging.getLogger(__name__)


# =============================================================================
# Trainer Class (lazy imports PyTorch)
# =============================================================================

class OrchestratorTrainer:
    """Trainer for orchestrator classifier."""
    
    # Default class labels
    DEFAULT_CLASSES = [
        'code', 'summary', 'math', 'knowledge', 'vision', 
        'ocr', 'conversation', 'tool_use'
    ]
    
    def __init__(
        self,
        model_dir: str = "models/orchestrator_custom",
        device: Optional[str] = None
    ):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        # Lazy import torch
        import torch
        self.torch = torch
        
        # Detect device
        if device:
            self.device = torch.device(device)
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
            logger.info("Using Apple Silicon MPS")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
            logger.info("Using CUDA")
        else:
            self.device = torch.device("cpu")
            logger.info("Using CPU")
        
        self.model = None
        self.embedder = None
        self.label_to_idx = {}
        self.idx_to_label = {}
    
    def _create_model(self, num_classes: int, use_pretrained: bool = True):
        """Create the classifier model."""
        import torch
        import torch.nn as nn
        
        class OrchestratorClassifier(nn.Module):
            """BiLSTM + Attention text classifier."""
            
            def __init__(
                self,
                embedding_dim: int = 384,
                hidden_dim: int = 256,
                num_classes: int = 8,
                num_layers: int = 2,
                dropout: float = 0.3,
            ):
                super().__init__()
                
                self.embedding_dim = embedding_dim
                self.hidden_dim = hidden_dim
                
                # BiLSTM encoder
                self.lstm = nn.LSTM(
                    input_size=embedding_dim,
                    hidden_size=hidden_dim,
                    num_layers=num_layers,
                    batch_first=True,
                    bidirectional=True,
                    dropout=dropout if num_layers > 1 else 0
                )
                
                # Attention mechanism
                self.attention = nn.Sequential(
                    nn.Linear(hidden_dim * 2, hidden_dim),
                    nn.Tanh(),
                    nn.Linear(hidden_dim, 1)
                )
                
                # Classification head
                self.classifier = nn.Sequential(
                    nn.Linear(hidden_dim * 2, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, num_classes)
                )
            
            def forward(self, x):
                """Forward pass."""
                import torch.nn.functional as F
                
                lstm_out, _ = self.lstm(x)
                attn_weights = self.attention(lstm_out)
                attn_weights = F.softmax(attn_weights, dim=1)
                context = torch.sum(attn_weights * lstm_out, dim=1)
                logits = self.classifier(context)
                return logits
        
        return OrchestratorClassifier(num_classes=num_classes)
    
    def _init_embedder(self):
        """Initialize sentence embedder."""
        if self.embedder is None:
            try:
                from sentence_transformers import SentenceTransformer
                logger.info("Loading embedding model...")
                self.embedder = SentenceTransformer('BAAI/bge-small-en-v1.5')
                self.embedder.to(self.device)
                logger.info("Embedder loaded")
            except Exception as e:
                logger.warning(f"Could not load embedder: {e}")
                self.embedder = None
    
    def load_data(self, data_path: str) -> List[Dict]:
        """Load training data from JSONL file."""
        data = []
        with open(data_path, 'r') as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
        
        logger.info(f"Loaded {len(data)} training examples")
        return data
    
    def prepare_labels(self, data: List[Dict]) -> None:
        """Prepare label mappings from data."""
        labels = set(item['label'] for item in data)
        
        # Start with default classes
        all_labels = list(self.DEFAULT_CLASSES)
        
        # Add any new labels from data
        for label in labels:
            if label not in all_labels:
                all_labels.append(label)
        
        self.label_to_idx = {label: idx for idx, label in enumerate(all_labels)}
        self.idx_to_label = {idx: label for label, idx in self.label_to_idx.items()}
        
        logger.info(f"Classes: {self.label_to_idx}")
    
    def train(
        self,
        data_path: str,
        epochs: int = 50,
        batch_size: int = 16,
        learning_rate: float = 1e-3,
        val_split: float = 0.1,
        patience: int = 10
    ) -> Dict:
        """Train the classifier from scratch."""
        import torch
        import torch.nn as nn
        from torch.utils.data import Dataset, DataLoader
        from torch.optim import AdamW
        from torch.optim.lr_scheduler import CosineAnnealingLR
        
        # Load data
        data = self.load_data(data_path)
        
        if len(data) < 5:
            logger.error(f"Not enough training data: {len(data)} samples")
            return {"error": "Insufficient training data"}
        
        # Prepare labels
        self.prepare_labels(data)
        
        # Initialize embedder
        self._init_embedder()
        
        if self.embedder is None:
            logger.error("Embedder not available")
            return {"error": "Embedder not available"}
        
        # Split data
        val_size = max(1, int(len(data) * val_split))
        train_data = data[:-val_size] if val_size > 0 else data
        val_data = data[-val_size:] if val_size > 0 else []
        
        logger.info(f"Train: {len(train_data)}, Val: {len(val_data)}")
        
        # Pre-compute embeddings
        logger.info("Computing embeddings for training data...")
        train_texts = [item['input'] for item in train_data]
        train_embeddings = self.embedder.encode(train_texts, convert_to_tensor=True)
        train_embeddings = train_embeddings.unsqueeze(1)  # [N, 1, 384]
        train_labels = torch.tensor([self.label_to_idx.get(item['label'], 0) for item in train_data])
        
        val_embeddings = None
        val_labels = None
        if val_data:
            val_texts = [item['input'] for item in val_data]
            val_embeddings = self.embedder.encode(val_texts, convert_to_tensor=True)
            val_embeddings = val_embeddings.unsqueeze(1)
            val_labels = torch.tensor([self.label_to_idx.get(item['label'], 0) for item in val_data])
        
        # Create simple dataset
        class SimpleDataset(Dataset):
            def __init__(self, embeddings, labels):
                self.embeddings = embeddings
                self.labels = labels
            def __len__(self):
                return len(self.labels)
            def __getitem__(self, idx):
                return self.embeddings[idx], self.labels[idx]
        
        train_dataset = SimpleDataset(train_embeddings, train_labels)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        val_loader = None
        if val_embeddings is not None:
            val_dataset = SimpleDataset(val_embeddings, val_labels)
            val_loader = DataLoader(val_dataset, batch_size=batch_size)
        
        # Initialize model
        self.model = self._create_model(num_classes=len(self.label_to_idx)).to(self.device)
        
        # Optimizer and scheduler
        optimizer = AdamW(self.model.parameters(), lr=learning_rate)
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.CrossEntropyLoss()
        
        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0
        history = {'train_loss': [], 'val_loss': [], 'val_acc': []}
        
        logger.info(f"Starting training for {epochs} epochs...")
        
        for epoch in range(epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            
            for embeddings, labels in train_loader:
                embeddings = embeddings.to(self.device)
                labels = labels.to(self.device)
                
                optimizer.zero_grad()
                logits = self.model(embeddings)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            history['train_loss'].append(train_loss)
            
            # Validation phase
            val_loss = 0.0
            val_acc = 0.0
            
            if val_loader:
                self.model.eval()
                correct = 0
                total = 0
                
                with torch.no_grad():
                    for embeddings, labels in val_loader:
                        embeddings = embeddings.to(self.device)
                        labels = labels.to(self.device)
                        
                        logits = self.model(embeddings)
                        loss = criterion(logits, labels)
                        val_loss += loss.item()
                        
                        preds = logits.argmax(dim=1)
                        correct += (preds == labels).sum().item()
                        total += labels.size(0)
                
                val_loss /= len(val_loader)
                val_acc = correct / total if total > 0 else 0
                
                history['val_loss'].append(val_loss)
                history['val_acc'].append(val_acc)
                
                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    self._save_checkpoint("best")
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        logger.info(f"Early stopping at epoch {epoch + 1}")
                        break
            
            scheduler.step()
            
            # Log progress
            if (epoch + 1) % 5 == 0 or epoch == 0:
                log_msg = f"Epoch {epoch + 1}/{epochs} - Train Loss: {train_loss:.4f}"
                if val_loader:
                    log_msg += f" - Val Loss: {val_loss:.4f} - Val Acc: {val_acc:.2%}"
                logger.info(log_msg)
        
        # Save final model
        self._save_checkpoint("final")
        self._save_config()
        
        logger.info(f"Training complete. Model saved to {self.model_dir}")
        
        return {
            'epochs': epoch + 1,
            'final_train_loss': history['train_loss'][-1],
            'final_val_loss': history['val_loss'][-1] if history['val_loss'] else None,
            'final_val_acc': history['val_acc'][-1] if history['val_acc'] else None,
            'history': history
        }
    
    def _save_checkpoint(self, name: str):
        """Save model checkpoint."""
        import torch
        path = self.model_dir / f"model_{name}.pt"
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'label_to_idx': self.label_to_idx,
        }, path)
        logger.info(f"Saved checkpoint: {path}")
    
    def _save_config(self):
        """Save model configuration."""
        config = {
            'num_classes': len(self.label_to_idx),
            'hidden_dim': 256,
            'embedding_dim': 384,
            'classes': list(self.label_to_idx.keys())
        }
        
        config_path = self.model_dir / "config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        labels_path = self.model_dir / "label_encoder.json"
        with open(labels_path, 'w') as f:
            json.dump(self.label_to_idx, f, indent=2)
    
    def load_model(self, checkpoint: str = "best"):
        """Load trained model."""
        import torch
        
        # Load config
        config_path = self.model_dir / "config.json"
        if config_path.exists():
            with open(config_path) as f:
                config = json.load(f)
        else:
            config = {'num_classes': 8}
        
        # Load labels
        labels_path = self.model_dir / "label_encoder.json"
        if labels_path.exists():
            with open(labels_path) as f:
                self.label_to_idx = json.load(f)
                self.idx_to_label = {int(v): k for k, v in self.label_to_idx.items()}
        
        # Initialize embedder
        self._init_embedder()
        
        # Load model
        self.model = self._create_model(num_classes=config.get('num_classes', 8)).to(self.device)
        
        checkpoint_path = self.model_dir / f"model_{checkpoint}.pt"
        if checkpoint_path.exists():
            state = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(state['model_state_dict'])
            if 'label_to_idx' in state:
                self.label_to_idx = state['label_to_idx']
                self.idx_to_label = {int(v): k for k, v in self.label_to_idx.items()}
            logger.info(f"Loaded model from {checkpoint_path}")
        else:
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        self.model.eval()
    
    def predict(self, query: str) -> Dict:
        """Predict routing for a query."""
        import torch
        import torch.nn.functional as F
        
        if self.model is None:
            self.load_model()
        
        self._init_embedder()
        
        # Get embedding
        with torch.no_grad():
            embedding = self.embedder.encode([query], convert_to_tensor=True)
            embedding = embedding.unsqueeze(1).to(self.device)
            
            logits = self.model(embedding)
            probs = F.softmax(logits, dim=1)
            
            pred_idx = logits.argmax(dim=1).item()
            confidence = probs[0, pred_idx].item()
            
            pred_label = self.idx_to_label.get(pred_idx, 'unknown')
        
        return {
            'adapter': pred_label,
            'confidence': confidence,
            'all_probs': {
                self.idx_to_label.get(i, f'class_{i}'): probs[0, i].item()
                for i in range(probs.size(1))
            }
        }


# =============================================================================
# Main
# =============================================================================

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Train orchestrator classifier from scratch"
    )
    
    parser.add_argument(
        '--step', type=str, 
        choices=['parse-logs', 'train', 'predict', 'all'],
        default='all',
        help='Step to run'
    )
    parser.add_argument(
        '--log-file', type=str, 
        default='logs/app.log',
        help='Log file to parse'
    )
    parser.add_argument(
        '--data-file', type=str,
        default='training/datasets/orchestrator_from_logs.jsonl',
        help='Training data file'
    )
    parser.add_argument(
        '--output-dir', type=str,
        default='models/orchestrator_custom',
        help='Output directory for trained model'
    )
    parser.add_argument('--epochs', type=int, default=50, help='Training epochs')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size')
    parser.add_argument('--learning-rate', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--query', type=str, help='Query for prediction')
    
    args = parser.parse_args()
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Step: Parse logs (no PyTorch needed)
    if args.step in ['parse-logs', 'all']:
        from training.orchestrator_log_parser import LogParser
        
        logger.info(f"Parsing logs from {args.log_file}...")
        
        log_parser = LogParser(args.log_file)
        entries = log_parser.parse()
        entries = log_parser.deduplicate(entries)
        
        # Show distribution
        dist = log_parser.get_class_distribution(entries)
        print("\nClass distribution:")
        for cls, count in sorted(dist.items(), key=lambda x: -x[1]):
            print(f"  {cls}: {count}")
        
        # Save training data
        log_parser.to_training_data(entries, args.data_file)
        print(f"\nSaved training data to: {args.data_file}")
        
        if args.step == 'parse-logs':
            return 0
    
    # Step: Train (requires PyTorch)
    if args.step in ['train', 'all']:
        trainer = OrchestratorTrainer(model_dir=args.output_dir)
        
        # Check if data exists
        data_path = Path(args.data_file)
        if not data_path.exists():
            logger.error(f"Training data not found: {args.data_file}")
            logger.info("Run with --step parse-logs first to generate training data")
            return 1
        
        # Train
        metrics = trainer.train(
            data_path=str(data_path),
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate
        )
        
        if 'error' not in metrics:
            print("\nTraining Results:")
            print(f"  Epochs: {metrics.get('epochs', 'N/A')}")
            print(f"  Final Train Loss: {metrics.get('final_train_loss', 'N/A'):.4f}")
            if metrics.get('final_val_acc'):
                print(f"  Final Val Accuracy: {metrics.get('final_val_acc'):.2%}")
    
    # Step: Predict
    if args.step == 'predict':
        if not args.query:
            print("Error: --query required for prediction")
            return 1
        
        trainer = OrchestratorTrainer(model_dir=args.output_dir)
        trainer.load_model()
        
        result = trainer.predict(args.query)
        print(f"\nQuery: {args.query}")
        print(f"Predicted Adapter: {result['adapter']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print("\nAll probabilities:")
        for cls, prob in sorted(result['all_probs'].items(), key=lambda x: -x[1]):
            print(f"  {cls}: {prob:.2%}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
