"""
Evaluation script for Transformer captioner.
"""
import os
import argparse
import torch
import json
from tqdm import tqdm

from models.transformer_decoder import TransformerDecoder
from utils.text import Vocabulary
from utils.data import load_features, load_captions, split_data, CaptionDataset, collate_fn
from utils.metrics import compute_all_metrics, save_metrics
from utils.decoding import decode_batch


def main(args):
    print("=" * 60)
    print("PART 3: Transformer Evaluation")
    print("=" * 60)
    
    # Setup - use CPU only
    device = torch.device("cpu")
    print(f"Using device: {device}")
    
    # Load data
    print("\nLoading data...")
    features_path = os.path.join(args.data_dir, 'features.pkl')
    csv_path = os.path.join(args.data_dir, 'results.csv')
    
    features = load_features(features_path)
    captions = load_captions(csv_path)
    
    # Load vocabulary
    vocab_path = os.path.join(args.save_dir, 'vocab.json')
    vocab = Vocabulary()
    vocab.load(vocab_path)
    print(f"Vocabulary size: {len(vocab.word2idx)}")
    
    # Split data
    print("\nCreating validation dataloader...")
    train_ids, val_ids = split_data(captions, train_ratio=0.8, seed=42)
    # Limit validation subset for faster evaluation (~30 minutes on M2 MacBook Air)
    val_ids = val_ids[:300]
    print(f"Validation images: {len(val_ids)}")
    
    # Create validation dataset
    val_dataset = CaptionDataset(features, captions, vocab, max_length=30, image_ids=val_ids, augment=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)
    
    # Load model
    print(f"\nLoading model from {args.checkpoint}...")
    model = TransformerDecoder(
        vocab_size=len(vocab.word2idx),
        d_model=512,
        num_heads=8,
        num_layers=6,
        d_ff=2048,
        feature_size=4096,
        max_seq_len=30,
        dropout=0.1
    ).to(device)
    
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    print("Model loaded successfully")
    
    # Evaluation
    print("\nEvaluating on validation set...")
    model.eval()
    
    all_pred_texts_greedy = []
    all_pred_texts_beam = []
    all_ref_texts = []
    all_image_ids = []
    
    # Wrap val_loader with tqdm
    val_loader_tqdm = tqdm(val_loader, desc="Decoding validation set", total=len(val_loader))
    
    with torch.no_grad():
        for batch in val_loader_tqdm:
            features_batch = batch['feature'].to(device)
            caption_batch = batch['caption']
            image_ids = batch['image_id']
            
            # Decode (greedy and beam for each batch)
            pred_seqs_greedy = decode_batch(model, features_batch, vocab, method='greedy', max_length=30, device=device)
            pred_seqs_beam = decode_batch(model, features_batch, vocab, method='beam', beam_size=args.beam, length_penalty=0.7, max_length=30, device=device)
            
            # Decode to text
            for seq in pred_seqs_greedy:
                all_pred_texts_greedy.append(vocab.decode(seq))
            for seq in pred_seqs_beam:
                all_pred_texts_beam.append(vocab.decode(seq))
            
            # Reference texts
            for caption in caption_batch:
                all_ref_texts.append(vocab.decode(caption.tolist()))
            
            all_image_ids.extend(image_ids)
    
    # Compute metrics (both greedy and beam)
    print("\nScoring (BLEU/METEOR/CIDEr) on greedy outputs...")
    metrics_greedy = compute_all_metrics(all_pred_texts_greedy, all_ref_texts)
    
    print("Scoring (BLEU/METEOR/CIDEr) on beam outputs...")
    metrics_beam = compute_all_metrics(all_pred_texts_beam, all_ref_texts)
    
    # Print results
    print("\n" + "=" * 60)
    print("Greedy Results:")
    print("=" * 60)
    for key, value in metrics_greedy.items():
        print(f"{key.upper()}: {value:.4f}")
    
    print("\n" + "=" * 60)
    print("Beam Results:")
    print("=" * 60)
    for key, value in metrics_beam.items():
        print(f"{key.upper()}: {value:.4f}")
    
    # Save metrics
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    
    all_metrics = {
        'greedy': metrics_greedy,
        'beam': metrics_beam
    }
    
    save_metrics(all_metrics, args.out)
    
    print(f"\nMetrics saved to {args.out}")
    print("=" * 60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate Transformer captioner')
    parser.add_argument('--data_dir', type=str, default='../data', help='Data directory')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_transformer.pt', help='Checkpoint path')
    parser.add_argument('--save_dir', type=str, default='runs', help='Save directory')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--beam', type=int, default=5, help='Beam size')
    parser.add_argument('--out', type=str, default='runs/eval/val_metrics.json', help='Output path for metrics')
    
    args = parser.parse_args()
    main(args)

