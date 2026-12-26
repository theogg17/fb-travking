"""End-to-end check of simulated prompts through the production JS reducer and scorer."""
import json
import sys
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from scripts.m25_plan import blocks, read, BASE
from scripts.m25_eval import Scores,reference
from scripts.m25_session import evaluate


def verify(source,labels):
    rows=read(source)
    scores=Scores(rows,reference(labels))
    queries=blocks(rows,'gap')
    answers=[]
    for q in queries:
        j=next(j for j,d in enumerate(rows[q['f']]['detections']) if d['track_id']==q['t'])
        answers.append(dict(q,id=scores.matches[q['f']].get(j)))
    program="""
    const engine=require('./scripts/m24.js');
    const data=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
    const s=engine(data.base,data.frames).session();
    const act=c=>s.apply({...c,author:'SIMULATION',clicks:0,ms:0});
    for(let id=1;id<=22;id++)act({op:'add',team:'Azul',number:id,name:'Sim '+id,f:0});
    for(const q of data.answers){
      if(!q.id) continue;
      try{act({...q,op:'range'})}
      catch(e){if(!e.message.startsWith('Conflicto'))throw e}
    }
    console.log(JSON.stringify(s.save({f:0,ms:0,clicks:0})));
    """
    payload=dict(base=BASE,answers=answers,frames=[[[d['track_id']] for d in r['detections']] for r in rows])
    proc=subprocess.run(['node','-e',program],input=json.dumps(payload),text=True,capture_output=True,check=True)
    with TemporaryDirectory() as temp:
        session=Path(temp)/'simulation.json'
        session.write_text(proc.stdout)
        actual=evaluate(source,labels,session,'simulation',{str(i):i for i in range(1,23)})
    expected=json.loads(Path('docs/m25-ranges.json').read_text())['m23_gap']['priority'][str(len(queries))]
    assert actual['result']['idtp']==expected['idtp']
    assert actual['nominal']['correct']==expected['correct']
    assert actual['assigned']==expected['named']
    print('Simulation verified',actual['result']['idtp'],actual['nominal'],actual['actions'])


if __name__=='__main__':
    verify(*map(Path,sys.argv[1:]))
