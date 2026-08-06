import sacrebleu


def compute_bleu(hyps, refs):
    return sacrebleu.corpus_bleu(hyps, [refs], tokenize='intl').score
