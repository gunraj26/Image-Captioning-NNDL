"""
Metrics for evaluating caption quality: BLEU, METEOR, CIDEr.
"""
import numpy as np
from typing import List, Dict
import json
import os


def compute_bleu_scores(predicted: List[str], reference: List[str]) -> Dict[str, float]:
    """Compute BLEU-1,2,3,4 scores.
    
    Args:
        predicted: List of predicted captions (strings)
        reference: List of reference captions (strings)
    
    Returns:
        Dict with keys 'bleu_1', 'bleu_2', 'bleu_3', 'bleu_4'
    """
    try:
        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
        
        smooth_func = SmoothingFunction().method1
        
        scores = {'bleu_1': [], 'bleu_2': [], 'bleu_3': [], 'bleu_4': []}
        
        for pred, ref in zip(predicted, reference):
            pred_tokens = pred.split()
            ref_tokens = ref.split()
            
            # BLEU-1 to BLEU-4
            for n in range(1, 5):
                key = f'bleu_{n}'
                try:
                    score = sentence_bleu([ref_tokens], pred_tokens, smoothing_function=smooth_func, weights=(1.0/n,) * n)
                    scores[key].append(score)
                except:
                    scores[key].append(0.0)
        
        # Average
        results = {key: np.mean(values) for key, values in scores.items()}
        
        return results
    except ImportError:
        print("Warning: NLTK not installed, skipping BLEU computation")
        return {'bleu_1': 0.0, 'bleu_2': 0.0, 'bleu_3': 0.0, 'bleu_4': 0.0}


def compute_meteor(predicted: List[str], reference: List[str]) -> float:
    """Compute METEOR score.
    
    Args:
        predicted: List of predicted captions
        reference: List of reference captions
    
    Returns:
        METEOR score (float)
    """
    try:
        from nltk.translate.meteor_score import meteor_score
        import nltk
        
        try:
            nltk.download('wordnet', quiet=True)
        except:
            pass
        
        scores = []
        for pred, ref in zip(predicted, reference):
            try:
                score = meteor_score([ref.split()], pred.split())
                scores.append(score)
            except:
                scores.append(0.0)
        
        return np.mean(scores)
    except (ImportError, Exception) as e:
        print(f"Warning: Could not compute METEOR: {e}")
        return 0.0


def compute_cider(predicted: List[str], reference: List[str], ref_captions_list: List[List[str]] = None) -> float:
    """Compute CIDEr score.
    
    Args:
        predicted: List of predicted captions
        reference: List of reference captions
        ref_captions_list: Optional list of lists (multiple references per image)
    
    Returns:
        CIDEr score (float)
    """
    try:
        from pycocoevalcap.cider.cider import Cider
        
        # Create format for pycocoevalcap
        gts = {}
        res = {}
        
        for i, (pred, ref) in enumerate(zip(predicted, reference)):
            img_id = str(i)
            res[img_id] = [{'caption': pred}]
            
            if ref_captions_list is not None and i < len(ref_captions_list):
                # Multiple references
                refs = [{'caption': ref_str} for ref_str in ref_captions_list[i]]
                refs.append({'caption': ref})
                gts[img_id] = refs
            else:
                gts[img_id] = [{'caption': ref}]
        
        # Compute CIDEr
        scorer = Cider()
        score, _ = scorer.compute_score(gts, res)
        
        return score
    except (ImportError, Exception) as e:
        print(f"Warning: Could not compute CIDEr with pycocoevalcap: {e}")
        # Fallback: simple n-gram overlap metric
        try:
            return _simple_cider_fallback(predicted, reference)
        except:
            print("Warning: CIDEr computation failed completely")
            return 0.0


def _simple_cider_fallback(predicted: List[str], reference: List[str]) -> float:
    """Simple n-gram overlap as CIDEr fallback."""
    total_score = 0.0
    count = 0
    
    for pred, ref in zip(predicted, reference):
        pred_tokens = set(pred.lower().split())
        ref_tokens = set(ref.lower().split())
        
        if len(ref_tokens) > 0:
            overlap = len(pred_tokens & ref_tokens) / len(ref_tokens)
            total_score += overlap
            count += 1
    
    return total_score / count if count > 0 else 0.0


def compute_all_metrics(predicted: List[str], reference: List[str], ref_captions_list: List[List[str]] = None) -> Dict[str, float]:
    """Compute all metrics: BLEU-1..4, METEOR, CIDEr.
    
    Args:
        predicted: List of predicted captions
        reference: List of reference captions
        ref_captions_list: Optional list of lists (multiple references)
    
    Returns:
        Dict with all metric scores
    """
    results = {}
    
    # BLEU scores
    bleu_scores = compute_bleu_scores(predicted, reference)
    results.update(bleu_scores)
    
    # METEOR
    meteor_score = compute_meteor(predicted, reference)
    results['meteor'] = meteor_score
    
    # CIDEr
    cider_score = compute_cider(predicted, reference, ref_captions_list)
    results['cider'] = cider_score
    
    return results


def save_metrics(metrics: Dict[str, float], filepath: str):
    """Save metrics to JSON file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    # Convert numpy types to Python types for JSON serialization
    metrics_json = {k: float(v) if isinstance(v, (np.generic, np.ndarray)) else v for k, v in metrics.items()}
    
    with open(filepath, 'w') as f:
        json.dump(metrics_json, f, indent=2)
    
    print(f"Metrics saved to {filepath}")

