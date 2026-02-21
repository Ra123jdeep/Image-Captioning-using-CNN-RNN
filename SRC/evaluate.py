from nltk.translate.bleu_score import sentence_bleu
from nltk.translate.meteor_score import meteor_score

def evaluate_model(predictions, references):
    bleu = [sentence_bleu([ref.split()], pred.split()) for pred, ref in zip(predictions, references)]
    meteor = [meteor_score([ref], pred) for pred, ref in zip(predictions, references)]
    return sum(bleu)/len(bleu), sum(meteor)/len(meteor)
