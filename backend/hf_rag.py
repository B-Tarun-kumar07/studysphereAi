from __future__ import annotations
import csv, io, json, re, time
import numpy as np
from pathlib import Path
from typing import Any

DATA_DIR=Path(__file__).resolve().parent/'hf_data'
INDEX_PATH=DATA_DIR/'faiss.index'
META_PATH=DATA_DIR/'chunks.json'
EMBED_MODEL='sentence-transformers/all-MiniLM-L6-v2'
GEN_MODEL='google/flan-t5-base'

class HFRAG:
    def __init__(self):
        import faiss
        from sentence_transformers import SentenceTransformer
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        import torch
        DATA_DIR.mkdir(parents=True,exist_ok=True)
        self.faiss=faiss
        self.embedder=SentenceTransformer(EMBED_MODEL)
        self.tokenizer=AutoTokenizer.from_pretrained(GEN_MODEL)
        self.generator=AutoModelForSeq2SeqLM.from_pretrained(GEN_MODEL)
        self.device='cpu'
        self.generator.to(self.device)
        self.torch=torch
        self.records=[]
        dim=self.embedder.get_sentence_embedding_dimension()
        self.index=faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
        if INDEX_PATH.exists() and META_PATH.exists():
            self.index=faiss.read_index(str(INDEX_PATH))
            self.records=json.loads(META_PATH.read_text(encoding='utf-8'))
        self.by_id={int(r['id']):r for r in self.records}
    @staticmethod
    def extract(name:str,data:bytes):
        ext=Path(name).suffix.lower()
        if ext=='.pdf':
            import fitz
            doc=fitz.open(stream=data,filetype='pdf')
            return [(i+1,p.get_text()) for i,p in enumerate(doc)]
        if ext=='.docx':
            from docx import Document
            doc=Document(io.BytesIO(data))
            return [(1,'\n'.join(p.text for p in doc.paragraphs))]
        if ext=='.csv':
            return [(i+1,' | '.join(row)) for i,row in enumerate(csv.reader(io.StringIO(data.decode('utf-8-sig'))))]
        if ext=='.txt':return [(1,data.decode('utf-8-sig',errors='replace'))]
        raise ValueError('Supported formats: PDF, DOCX, TXT and CSV')
    @staticmethod
    def split(text:str,size:int=180,overlap:int=30):
        words=text.split();out=[];step=max(1,size-overlap)
        for i in range(0,len(words),step):
            part=' '.join(words[i:i+size])
            if part:out.append(part)
        return out
    def add_document(self,name:str,data:bytes):
        pages=self.extract(name,data);new=[]
        for page,text in pages:
            for chunk in self.split(text):new.append({'name':name,'page':page,'text':chunk})
        if not new:return 0
        start=max([int(r['id']) for r in self.records],default=0)+1
        for i,r in enumerate(new):r['id']=start+i
        vectors=self.embedder.encode([r['text'] for r in new],normalize_embeddings=True,convert_to_numpy=True)
        self.index.add_with_ids(vectors,np.asarray([r['id'] for r in new],dtype='int64'))
        self.records.extend(new);self.by_id.update({r['id']:r for r in new});self.save()
        return len(new)
    def save(self):
        self.faiss.write_index(self.index,str(INDEX_PATH));META_PATH.write_text(json.dumps(self.records,ensure_ascii=False,indent=2),encoding='utf-8')
    def retrieve(self,question:str,k:int=5):
        if self.index.ntotal==0:return []
        vector=self.embedder.encode([question],normalize_embeddings=True,convert_to_numpy=True)
        scores,ids=self.index.search(vector,min(k,self.index.ntotal));out=[]
        for score,cid in zip(scores[0],ids[0]):
            if cid!=-1 and int(cid) in self.by_id:out.append({**self.by_id[int(cid)],'score':float(score)})
        return out
    def answer(self,question:str,k:int=5):
        sources=self.retrieve(question,k)
        if not sources:return {'answer':"I couldn't find enough information in the uploaded documents to answer reliably.",'sources':[],'latency_ms':0}
        context='\n'.join('['+s['name']+', page '+str(s['page'])+'] '+s['text'] for s in sources)
        prompt='Answer only from the evidence. If not supported, say so. Give a concise answer and cite file and page.\nQuestion: '+question+'\nEvidence: '+context+'\nAnswer:'
        started=time.perf_counter();inputs=self.tokenizer(prompt,return_tensors='pt',truncation=True,max_length=1024).to(self.device)
        with self.torch.inference_mode():output=self.generator.generate(**inputs,max_new_tokens=220,num_beams=2,do_sample=False)
        text=self.tokenizer.decode(output[0],skip_special_tokens=True).strip()
        return {'answer':text,'sources':sources,'latency_ms':round((time.perf_counter()-started)*1000,1)}
