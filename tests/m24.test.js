'use strict';
const test=require('node:test'), assert=require('node:assert/strict'), editor=require('../scripts/m24.js');
function fixture(){
 const engine=editor('abc',[[[1],[2]],[[1],[2]],[[2]],[[1],[2]],[[3]],[[3]]]);
 const s=engine.session();
 const send=(op,fields={})=>s.apply({author:'test',ms:0,clicks:0,f:0,op,...fields});
 const add=(number,team='Azul')=>send('add',{name:'Demo',team,number});
 const assign=(t,id,f=0,future=false)=>send('assign',{t,id,f,future});
 const at=(t,f)=>engine.part(s.state,t,f)[2];
 const save=()=>structuredClone(s.save({ms:0,clicks:0,f:0}));
 return {engine,s,send,add,assign,at,save};
}
test('join over gap and reject simultaneous identities atomically',()=>{
 const {add,assign,at,save}=fixture();
 add(7);assign(1,1);assign(3,1,4);
 const before=save();
 assert.throws(()=>assign(2,1),/Conflicto/);assert.deepEqual(save(),before);
 assert.equal(at(3,5),1);
});
test('future swap and cut preserve history',()=>{
 const {add,assign,at,send}=fixture();
 add(9);add(15);assign(1,1);assign(2,2);
 send('swap',{t:1,b:2,f:1});
 assert.deepEqual([at(1,0),at(2,0),at(1,1),at(2,1)],[1,2,2,1]);
 send('split',{t:1,f:3});assert.equal(at(1,3),null);assert.equal(at(1,1),2);
 assert.throws(()=>send('split',{t:1,f:3}));
});
test('reject invisible, missing and invalid references',()=>{
 const {send,assign}=fixture();
 assert.throws(()=>assign(1,1));assert.throws(()=>assign(1,null,2));
 assert.throws(()=>send('split',{t:1,f:6}));
 assert.throws(()=>send('swap',{t:1,b:1}));
 assert.throws(()=>editor('bad',[[[1],[1]]]));
});
test('substitution closes previous tenure and releases future',()=>{
 const {add,assign,at,send}=fixture();
 add(7);assert.throws(()=>add(7));add(7,'Blanco');assign(1,1);assign(3,1,4);
 send('sub',{id:1,f:1,name:'Nuevo',team:'Azul',number:7});
 assert.equal(at(1,0),1);assert.equal(at(1,1),null);assert.equal(at(3,4),null);
 assert.throws(()=>assign(1,3,0));assert.throws(()=>assign(3,1,4));
 assign(1,3,1);assert.equal(at(1,3),3);
});
test('replay is deterministic after undo, redo and branching',()=>{
 const {add,assign,send,s,engine,save}=fixture();
 add(9);assign(1,1,1,true);send('undo');send('redo');send('undo');assign(2,1);
 assert.throws(()=>send('redo'));assert.deepEqual(engine.session(save()).state,s.state);
 for(const mutate of [d=>d.base='xyz',d=>d.events[0].rev=10,d=>d.events[0].delta=[],d=>d.stats.clicks=-1,
    d=>d.events[0].ms=10,d=>d.events[0].name='Otro',d=>d.events[0].author='']){
  const doc=save();mutate(doc);assert.throws(()=>engine.session(doc));
 }
});
test('manual boundaries limit replacements and swaps',()=>{
 const {add,assign,send,at}=fixture();
 add(1);add(2);assign(1,1);assign(1,2,3,true);send('swap',{t:1,b:2,f:1});
 assert.equal(at(1,3),2);assert.equal(at(2,3),1);
});
test('guided interval has exact bounds, conflict check and reversible progress',()=>{
 const {add,send,at,save,engine,s}=fixture();
 add(8);
 const q={t:1,lo:0,hi:2,f:1,id:1};
 send('range',q);
 assert.equal(at(1,1),1);assert.equal(at(1,3),null);
 assert.throws(()=>send('range',{...q,t:2}),/Conflicto/);
 assert.throws(()=>send('range',{...q,hi:4}),/cortes/);
 assert.throws(()=>send('range',{...q,hi:3}),/Intervalo/);
 send('defer',{...q,t:2});assert.equal(s.state.marks['2/0/2'],-1);
 send('undo');assert.equal(s.state.marks['2/0/2'],undefined);
 send('undo');assert.equal(at(1,1),null);send('redo');
 assert.deepEqual(engine.session(save()).state,s.state);
});
