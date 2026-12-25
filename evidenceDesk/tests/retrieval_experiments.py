"""Run from project root: python -m tests.retrieval_experiments."""
import csv
import json
from pathlib import Path
from statistics import mean
from datetime import datetime
import chromadb
from src.ingestion import process_document
from src.embeddings import embed_texts
from src.evaluation import retrieval_precision, retrieval_recall
from src.config import EMBEDDING_MODEL_NAME

ROOT = Path(__file__).resolve().parent.parent
KS = (1, 3, 5, 7, 10)
THRESHOLDS = (None, .3, .5, .7, .9, 1.2, 1.5)
CHUNK_CONFIGS = [(80,15)] + [(s,o) for s in (40,80,120,160) for o in (0,10,15,20) if (s,o)!=(80,15)]

def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def run():
    baseline = load(ROOT/'reports/baseline/evaluation_dataset.json')
    expanded = load(ROOT/'data/evaluation_dataset.json')
    if len(baseline)!=25 or len(expanded)!=50 or expanded[:25]!=baseline:
        raise ValueError('Expected original 25 questions followed by 25 new questions.')
    old_docs = sorted((ROOT/'reports/baseline/documents').glob('*.txt'))
    new_docs = sorted((ROOT/'data').glob('*.txt'))
    if len(old_docs)!=2 or len(new_docs)!=17:
        raise ValueError(f'Expected 2 baseline and 17 expanded documents; found {len(old_docs)}, {len(new_docs)}.')
    if any((ROOT/'data'/p.name).read_bytes()!=p.read_bytes() for p in old_docs):
        raise ValueError('Original documents changed.')
    if any(set(q['relevant_sources'])-{p.name for p in new_docs} for q in expanded):
        raise ValueError('Dataset contains unknown source labels.')
    out = ROOT/'reports'/('retrieval_experiments_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir(parents=True,exist_ok=False)
    vectors = embed_texts([q['question'] for q in expanded])
    client = chromadb.EphemeralClient()
    rows=[]
    def experiment(docs,size,overlap,corpus):
        chunks=[c for p in docs for c in process_document(p,chunk_size=size,overlap=overlap)]
        texts=[c['text'] for c in chunks]
        name=f'exp_{corpus}_{size}_{overlap}'
        col=client.create_collection(name=name,metadata={'hnsw:space':'cosine'})
        try:
            col.add(ids=[str(i) for i in range(len(chunks))],documents=texts,embeddings=embed_texts(texts),metadatas=[{'source':c['source']} for c in chunks])
            count=25 if corpus=='original' else 50
            result=col.query(query_embeddings=vectors[:count],n_results=min(max(KS),len(chunks)),include=['metadatas','distances'])
            ranked=[[{'source':m['source'],'distance':float(d)} for m,d in zip(ms,ds)] for ms,ds in zip(result['metadatas'],result['distances'])]
            subsets=[('original25',range(25))] if corpus=='original' else [('original25',range(25)),('expanded50',range(50))]
            for subset,indices in subsets:
                for k in KS:
                    for threshold in THRESHOLDS:
                        ps=[]; rs=[]; negatives=[]; positives=[]; counts=[]
                        for i in indices:
                            q=expanded[i]
                            selected=[c for c in ranked[i][:k] if threshold is None or c['distance']<=threshold]
                            counts.append(len(selected))
                            if q['answerable']:
                                ps.append(retrieval_precision(selected,q['relevant_sources']))
                                rs.append(retrieval_recall(selected,q['relevant_sources']))
                                positives.append(bool(selected))
                            else:
                                negatives.append(not selected)
                        p,r=mean(ps),mean(rs)
                        rows.append(dict(corpus=corpus,subset=subset,chunk_size=size,overlap=overlap,top_k=k,threshold='raw' if threshold is None else threshold,total_chunks=len(chunks),precision=p,recall=r,f1=2*p*r/(p+r) if p+r else 0,answerable_nonempty_rate=mean(positives),unanswerable_empty_rate=mean(negatives),mean_chunks=mean(counts)))
            print(f'{corpus}: size={size}, overlap={overlap}, chunks={len(chunks)}',flush=True)
        finally:
            client.delete_collection(name)
    experiment(old_docs,80,15,'original')
    for size,overlap in CHUNK_CONFIGS:
        experiment(new_docs,size,overlap,'expanded')
    with (out/'results.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    candidates=[r for r in rows if r['subset']=='expanded50' and r['threshold']!='raw']
    candidates.sort(key=lambda r:(r['recall'],r['precision'],r['unanswerable_empty_rate'],-r['mean_chunks']),reverse=True)
    comparisons=[r for r in rows if r['chunk_size']==80 and r['overlap']==15 and r['top_k']==3 and r['threshold'] in ('raw',1.5)]
    summary={'embedding_model':EMBEDDING_MODEL_NAME,'ranking':'recall first, then precision, then unanswerable empty rate, then fewer chunks','comparisons':comparisons,'top_10':candidates[:10]}
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('\nBASELINE COMPARISONS\n',json.dumps(comparisons,indent=2))
    print('\nTOP 5 CONFIGURATIONS\n',json.dumps(candidates[:5],indent=2))
    print(f'\nSaved {len(rows)} comparisons to {out}')

if __name__=='__main__':
    run()
