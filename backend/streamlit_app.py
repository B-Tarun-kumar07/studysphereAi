import streamlit as st
from hf_rag import HFRAG
st.set_page_config(page_title='StudySphere AI',page_icon='📚',layout='wide')
st.title('📚 StudySphere AI')
st.caption('Hugging Face · Sentence Transformers · FAISS · Streamlit')
@st.cache_resource(show_spinner='Loading embedding and language models…')
def get_rag():return HFRAG()
try:rag=get_rag()
except Exception as e:
 st.error('Could not load the Hugging Face models. Check internet access and installed dependencies.')
 st.exception(e);st.stop()
with st.sidebar:
 st.header('Knowledge base')
 files=st.file_uploader('Upload study documents',type=['pdf','docx','txt','csv'],accept_multiple_files=True)
 if st.button('Process uploads',disabled=not files):
  try:
   for file in files:
    count=rag.add_document(file.name,file.getvalue());st.success(f'{file.name}: indexed {count} passages')
  except Exception as e:st.error(str(e))
 st.metric('Indexed passages',rag.index.ntotal)
 st.caption('Embeddings: '+rag.embedder.__class__.__name__)
 tab=st.radio('Workspace',['Ask documents','Study questions','System info'])
if tab=='Ask documents':
 st.subheader('Ask your documents')
 question=st.text_input('Question',placeholder='What does the source say about…')
 top_k=st.slider('Retrieved passages',1,10,5)
 if st.button('Ask',type='primary',disabled=not question):
  with st.spinner('Searching FAISS and drafting an evidence-based answer…'):
   result=rag.answer(question,top_k)
  st.markdown('### Answer');st.write(result['answer']);st.caption(f"Measured answer time: {result['latency_ms']} ms")
  st.markdown('### Retrieved evidence')
  for src in result['sources']:
   with st.expander(f"{src['name']} · page {src['page']} · similarity {src['score']:.3f}"):
    st.write(src['text'])
elif tab=='Study questions':
 st.subheader('Study questions')
 topic=st.text_input('Topic or concept')
 if st.button('Generate questions',disabled=not topic):
  r=rag.answer('Create three study questions about '+topic+' and provide concise answers, using only the evidence.',5)
  st.write(r['answer'])
  for src in r['sources']:
   with st.expander(f"{src['name']} · page {src['page']}"):st.write(src['text'])
else:
 st.subheader('System information')
 st.write({'embedding_model':'sentence-transformers/all-MiniLM-L6-v2','vector_index':'FAISS IndexIDMap2 + cosine similarity','language_model':'google/flan-t5-base','indexed_passages':rag.index.ntotal})
 st.info('Models run locally after their first download. Google Colab is available for GPU-backed development and experiments.')
