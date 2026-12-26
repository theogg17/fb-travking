// Shared by the offline browser and the headless exporter. Intervals are [lo, hi).
'use strict';
function editor24(base, frames) {
  const check = (ok, msg='Revisión inválida') => { if (!ok) throw Error(msg) };
  const valid = (x, max=Number.MAX_SAFE_INTEGER) => Number.isSafeInteger(x) && x>=0 && x<=max;
  const text = x => typeof x==='string' && x.trim() && x.length<=60 && !/[\x00-\x1f]/.test(x);
  const times = new Map(), n = frames.length;
  frames.forEach((row,f) => {
    for (const [t] of row) {
      check(valid(t) && t>0);
      if (!times.has(t)) times.set(t,[]);
      const a=times.get(t);
      check(a.at(-1)!==f,'ID automático duplicado');
      a.push(f);
    }
  });
  const initial = {people:{}, tracks:{}, marks:{}};
  for (const [t,a] of times) initial.tracks[t]=[[a[0],a.at(-1)+1,null]];
  const part=(s,t,f)=>s.tracks[t]?.find(([l,h])=>l<=f && f<h);
  function validate(s) {
    const occupied=new Map();
    for (const [key,p] of Object.entries(s.people)) {
      for (const [other,q] of Object.entries(s.people)) {
        if (other<key && p.team===q.team && p.number===q.number)
          check(p.end<=q.start || q.end<=p.start,'Dorsal ocupado en ese equipo y período');
      }
    }
    for (const [t,a] of times) {
      for (const [lo,hi,id] of s.tracks[t]) {
        if (id===null) continue;
        const p=s.people[id];
        check(p && lo>=p.start && hi<=p.end,'Fuera del período activo de la ficha');
        if (!occupied.has(id)) occupied.set(id,new Map());
        const used=occupied.get(id);
        for (const f of a) if (lo<=f && f<hi) {
          if (used.has(f)) throw Error('Conflicto en cuadro '+f+' entre T'+used.get(f)+' y T'+t);
          used.set(f,t);
        }
      }
    }
  }
  function change(old,c) {
    const {op,f,t,id,b}=c;
    const s={people:{...old.people},tracks:{...old.tracks},marks:{...old.marks}};
    const visible=k=>times.get(k)?.includes(f);
    const put=(k,next,cut)=>{
      const a=part(old,k,f), [l,h,prior]=a;
      check(cut || prior!==next,'Ya está asignado');
      const start=cut?f:l;
      s.tracks[k]=old.tracks[k].flatMap(r=>r!==a?[r]:
        [...(start>l?[[l,start,prior]]:[]),[start,h,next]]);
    };
    if (op==='add'||op==='sub') {
      check(['Azul','Blanco','Árbitro'].includes(c.team) && valid(c.number,99) && text(c.name),'Revisá equipo, número y nombre');
      check(Object.keys(old.people).length<100,'Plantel completo');
      if (op==='sub') {
        check(valid(id) && old.people[id]?.start<f && old.people[id].end===n,'Elegí una ficha activa anterior');
        check(old.people[id].team===c.team,'La sustitución debe ser del mismo equipo');
        s.people[id]={...old.people[id],end:f};
        for (const [k,parts] of Object.entries(old.tracks))
          s.tracks[k]=parts.flatMap(([l,h,x])=>x!==id || h<=f?[[l,h,x]]:
            [...(l<f?[[l,f,id]]:[]),[Math.max(l,f),h,null]]);
      }
      s.people[Object.keys(old.people).length+1]={name:c.name.trim(),number:c.number,team:c.team,start:op==='sub'?f:0,end:n};
    } else {
      check(visible(t),'Elegí una trayectoria visible');
      const [l,h,x]=part(old,t,f);
      if (op==='range'||op==='defer') {
        const {lo,hi}=c;
        check(valid(lo) && valid(hi,n) && lo<=f && f<hi && visible(t)
          && times.get(t).includes(lo) && times.get(t).includes(hi-1),'Intervalo inválido');
        const key=[t,lo,hi].join('/');
        if (op==='defer') {
          check(old.marks[key]!==-1,'Ya quedó pendiente');
          s.marks[key]=-1;
        } else {
          check(valid(id) && old.people[id],'Elegí una ficha');
          check(l<=lo && hi<=h,'Hay cortes manuales. Revisá en Edición para conservarlos');
          check(old.marks[key]!==id || x!==id,'Ya está confirmado');
          s.marks[key]=id;
          s.tracks[t]=old.tracks[t].flatMap(r=>r[0]!==l?[r]:
            [...(lo>l?[[l,lo,x]]:[]),[lo,hi,id],...(hi<h?[[hi,h,x]]:[])]);
        }
      } else if (op==='swap') {
        check(t!==b && visible(b),'Elegí otro jugador visible');
        const y=part(old,b,f)[2];
        check(x!==y,'Las dos trayectorias están sin identificar');
        put(t,y,true); put(b,x,true);
      } else if (op==='split') {
        check(times.get(t).some(q=>q>=l && q<f),'El corte requiere observaciones anteriores en el tramo');
        put(t,null,true);
      } else {
        check(op==='assign' && (id===null || (valid(id) && old.people[id])) && typeof c.future==='boolean');
        check(x!==id,'Sin cambios');
        put(t,id,c.future);
      }
    }
    validate(s);
    return s;
  }
  const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
  function transaction(s,c) {
    const next=change(s,c), delta=[];
    for (const type of ['people','tracks','marks']) {
      for (const [k,v] of Object.entries(next[type])) {
        const prev=s[type][k]??null;
        if (prev!==v && !same(prev,v)) delta.push([type,k,prev,v]);
      }
    }
    return delta;
  }
  function session(doc={version:1,base,events:[]}) {
    check(doc.version===1 && doc.base===base && Array.isArray(doc.events),'Sesión de otra versión o corrida');
    let state=initial;
    const done=[],redo=[],events=[];
    function apply(c,replay=false) {
      check(events.length<10000 && text(c.author) && valid(c.f,n-1) && valid(c.ms) && valid(c.clicks)
        && c.ms>=(events.at(-1)?.ms??0) && c.clicks>=(events.at(-1)?.clicks??0));
      const undo=c.op==='undo', again=c.op==='redo';
      let delta;
      if (undo || again) {
        const entry=(undo?done:redo).at(-1);
        check(entry,'No hay cambios pendientes');
        delta=undo?entry.map(([type,k,x,y])=>[type,k,y,x]):entry;
      } else delta=transaction(state,c);
      if (replay) check(c.rev===events.length+1 && same(c.delta,delta),'Historial inconsistente');
      const next={people:{...state.people},tracks:{...state.tracks},marks:{...state.marks}};
      for (const [type,k,before,after] of delta) {
        check(same(next[type][k]??null,before));
        if (after===null) delete next[type][k]; else next[type][k]=after;
      }
      if (undo) redo.push(done.pop());
      else if (again) done.push(redo.pop());
      else { done.push(delta); redo.length=0 }
      state=next;
      events.push({...c,rev:events.length+1,delta});
    }
    for (const c of doc.events) apply(c,true);
    const stats=doc.stats??{ms:0,clicks:0,f:0};
    check(valid(stats.ms) && valid(stats.clicks) && valid(stats.f,n-1) &&
      stats.ms>=(events.at(-1)?.ms??0) && stats.clicks>=(events.at(-1)?.clicks??0));
    return {apply,events,stats,get state(){return state},canUndo:()=>!!done.length,canRedo:()=>!!redo.length,
      save:stats=>({version:1,base,events,stats})};
  }
  return {session,part,times};
}
if (typeof module!=='undefined') module.exports=editor24;
