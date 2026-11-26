from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from io import BytesIO
import json, base64, os
import numpy as np
from PIL import Image
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'cdt502_outputs'
meta=np.load(OUT/'phashes.npz',allow_pickle=False)
labels={int(i): (str(y).lower()=='positive') for i,y in enumerate(meta['labels'])}
train=np.load(OUT/'gray_train_(64, 64).npz')
ids=train['idx']; X=train['X']; y=np.array([labels[int(i)] for i in ids],dtype=int)
model=make_pipeline(StandardScaler(),LogisticRegression(C=1.0,max_iter=1000,random_state=42))
model.fit(X,y)
test=np.load(OUT/'gray_test_(64, 64).npz'); test_idx=test['idx'];
def img_data(idx):
    p=str(meta['paths'][int(idx)])
    p=Path(p)
    if not p.is_absolute(): p=ROOT/p
    if not p.exists():
        # dataset is arranged by the class encoded in the matching label
        cls='Positive' if labels[int(idx)] else 'Negative'
        p=ROOT/'Dataset'/cls/(str(idx+1).zfill(5)+'.jpg')
    return base64.b64encode(p.read_bytes()).decode() if p.exists() else ''
def predict(raw):
    im=Image.open(BytesIO(raw)).convert('L').resize((64,64))
    x=np.asarray(im,dtype=np.float32).reshape(1,-1)
    return float(model.predict_proba(x)[0,1])
class Handler(BaseHTTPRequestHandler):
    def respond(self,status,body,typ='application/json'):
        b=body if isinstance(body,bytes) else body.encode()
        self.send_response(status); self.send_header('Content-Type',typ); self.send_header('Access-Control-Allow-Origin','*'); self.send_header('Content-Length',str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path=='/api/random':
            i=int(np.random.choice(test_idx)); self.respond(200,json.dumps({'image':'data:image/jpeg;base64,'+img_data(i),'true_label':'crack' if labels[int(i)] else 'no crack','score':float(model.predict_proba(test['X'][np.where(test_idx==i)[0][0]].reshape(1,-1))[0,1])})); return
        self.respond(200,(ROOT/'index.html').read_text(encoding='utf-8'),'text/html; charset=utf-8')
    def do_POST(self):
        if self.path!='/api/predict': self.respond(404,'{}'); return
        n=int(self.headers.get('Content-Length','0')); raw=self.rfile.read(n)
        try: self.respond(200,json.dumps({'score':predict(raw)}))
        except Exception as e: self.respond(400,json.dumps({'error':str(e)}))
    def log_message(self,*a): pass
print('Model trained from saved 64x64 grayscale training array; open http://127.0.0.1:8765')
HTTPServer(('0.0.0.0',int(os.environ.get('PORT','8765'))),Handler).serve_forever()
