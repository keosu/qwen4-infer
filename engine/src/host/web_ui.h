// Single-page chat UI served at "/" by tools/server.cpp. Talks to
// /v1/chat/completions with stream=true and shows reasoning separately.
#pragma once

namespace qwen4 {

inline const char* kWebUi = R"HTML(<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><title>qwen4-infer</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 body{font-family:system-ui,"Segoe UI","Microsoft YaHei",sans-serif;max-width:860px;margin:0 auto;padding:16px;background:#f7f7f8}
 h1{font-size:18px;margin:4px 0 12px} #log{display:flex;flex-direction:column;gap:10px;margin-bottom:12px}
 .msg{padding:10px 14px;border-radius:10px;white-space:pre-wrap;line-height:1.55}
 .user{background:#dbeafe;align-self:flex-end;max-width:80%} .assistant{background:#fff;border:1px solid #e5e7eb}
 details{color:#6b7280;font-size:13px;margin-bottom:6px} summary{cursor:pointer}
 .stats{color:#9ca3af;font-size:12px;margin-top:6px} #bar{display:flex;gap:8px;align-items:flex-end}
 textarea{flex:1;font:inherit;padding:8px;border-radius:8px;border:1px solid #d1d5db;min-height:44px}
 button,select{font:inherit;padding:8px 12px;border-radius:8px;border:1px solid #d1d5db;background:#fff;cursor:pointer}
</style></head><body>
<h1>qwen4-infer · Qwen4-35B-A3B on Radeon 890M</h1>
<div id="log"></div>
<div id="bar">
 <textarea id="input" placeholder="输入消息，Enter 发送，Shift+Enter 换行"></textarea>
 <select id="effort"><option value="off">思考: 关</option><option value="low" selected>思考: 低</option>
  <option value="high">思考: 高</option><option value="xhigh">思考: 最高</option></select>
 <button id="send">发送</button><button id="clear">清空</button>
</div>
<script>
const log=document.getElementById('log'),input=document.getElementById('input');
let history=[],busy=false;
function add(cls){const d=document.createElement('div');d.className='msg '+cls;log.appendChild(d);return d;}
async function send(){
 const text=input.value.trim(); if(!text||busy) return; busy=true; input.value='';
 add('user').textContent=text; history.push({role:'user',content:text});
 const box=add('assistant'), det=document.createElement('details'), sum=document.createElement('summary'),
       think=document.createElement('div'), body=document.createElement('div'), stats=document.createElement('div');
 sum.textContent='思考过程'; det.append(sum,think); stats.className='stats'; box.append(det,body,stats);
 let reasoning='',content='';
 const res=await fetch('/v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({messages:history,stream:true,reasoning_effort:document.getElementById('effort').value})});
 const reader=res.body.getReader(),dec=new TextDecoder(); let buf='';
 for(;;){const {done,value}=await reader.read(); if(done) break; buf+=dec.decode(value,{stream:true});
  let i; while((i=buf.indexOf('\n\n'))>=0){const line=buf.slice(0,i).trim(); buf=buf.slice(i+2);
   if(!line.startsWith('data:')) continue; const data=line.slice(5).trim(); if(data==='[DONE]') continue;
   const j=JSON.parse(data), d=(j.choices&&j.choices[0].delta)||{};
   if(d.reasoning_content){reasoning+=d.reasoning_content; think.textContent=reasoning;}
   if(d.content){content+=d.content; body.textContent=content;}
   if(j.timings) stats.textContent=`prompt ${j.timings.prompt_n} tok (${j.timings.prompt_per_second.toFixed(1)} tok/s) · `+
     `生成 ${j.timings.predicted_n} tok (${j.timings.predicted_per_second.toFixed(1)} tok/s)`;
   window.scrollTo(0,document.body.scrollHeight);}}
 if(!reasoning) det.remove();
 history.push({role:'assistant',content:content,reasoning_content:reasoning}); busy=false;
}
document.getElementById('send').onclick=send;
document.getElementById('clear').onclick=()=>{history=[];log.innerHTML='';};
input.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();send();}});
</script></body></html>
)HTML";

}  // namespace qwen4
