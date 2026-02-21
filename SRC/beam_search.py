import numpy as np
from keras.preprocessing.sequence import pad_sequences

def beam_search_predict(feature, model, tokenizer, max_length=34, beam_index=3):
    start = [tokenizer.word_index['startseq']]
    sequences = [[start, 0.0]]

    while len(sequences[0][0]) < max_length:
        all_candidates = []
        for seq, score in sequences:
            padded = pad_sequences([seq], maxlen=max_length)
            preds = model.predict([feature, padded], verbose=0)
            top_preds = np.argsort(preds[0])[-beam_index:]

            for word in top_preds:
                new_seq = seq + [word]
                new_score = score - np.log(preds[0][word])
                all_candidates.append([new_seq, new_score])
        sequences = sorted(all_candidates, key=lambda tup: tup[1])[:beam_index]

    final_seq = sequences[0][0]
    inv_map = {v: k for k, v in tokenizer.word_index.items()}
    final_caption = ' '.join([inv_map.get(i, '') for i in final_seq])
    return final_caption
