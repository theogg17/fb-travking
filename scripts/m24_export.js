// node scripts/m24_export.js automatico.jsonl session.json reviewed.jsonl
'use strict';
const fs=require('node:fs'), crypto=require('node:crypto'), editor=require('./m24.js');
const [source,file,out]=process.argv.slice(2);
const data=fs.readFileSync(source), base=crypto.createHash('sha256').update(data).digest('hex');
const rows=data.toString().trimEnd().split('\n').map(line=>JSON.parse(line));
const engine=editor(base,rows.map((r,f)=>{
  if(r.frame!==f) throw Error('Frame gap');
  return r.detections.map(d=>[d.track_id]);
}));
const session=engine.session(JSON.parse(fs.readFileSync(file,'utf8')));
const result=rows.map(r=>{
  for(const d of r.detections){
    const [lo,,id]=engine.part(session.state,d.track_id,r.frame);
    d.entity_id=id;
    d.review_part=d.track_id+'@'+lo;
  }
  return JSON.stringify(r)+'\n';
}).join('');
fs.writeFileSync(out,result,{flag:'wx'});
console.log(JSON.stringify({base,people:session.state.people,events:session.events.length,stats:session.stats}));
