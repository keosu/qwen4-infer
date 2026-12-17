// Single-page chat UI served at "/" by tools/server.cpp. Talks to
// /v1/chat/completions with stream=true and shows reasoning separately.
// Replies are split into text and fenced code blocks (copy button); HTML / SVG
// blocks get a preview that renders them in a sandboxed iframe (scripts run,
// but without access to this page or the server's origin).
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
 .body{white-space:normal} .txt{white-space:pre-wrap}
 details{color:#6b7280;font-size:13px;margin-bottom:6px} summary{cursor:pointer}
 .stats{color:#9ca3af;font-size:12px;margin-top:6px} #bar{display:flex;gap:8px;align-items:flex-end}
 textarea{flex:1;font:inherit;padding:8px;border-radius:8px;border:1px solid #d1d5db;min-height:44px}
 button,select{font:inherit;padding:8px 12px;border-radius:8px;border:1px solid #d1d5db;background:#fff;cursor:pointer}
 .code{border:1px solid #e5e7eb;border-radius:8px;margin:8px 0;overflow:hidden}
 .code-head{display:flex;gap:6px;align-items:center;background:#f3f4f6;padding:4px 8px;font-size:12px}
 .code-head .lang{flex:1;color:#6b7280} .code-head button{padding:2px 10px;font-size:12px;border-radius:6px}
 .code-head .pv-btn{background:#2563eb;color:#fff;border-color:#2563eb}
 pre{margin:0;padding:10px 12px;overflow-x:auto;background:#1f2937;color:#e5e7eb;font:13px/1.5 Consolas,"Courier New",monospace;white-space:pre}
 #pv{position:fixed;inset:0;background:rgba(0,0,0,.45);display:flex;align-items:center;justify-content:center;z-index:10}
 #pv[hidden]{display:none}
 .pv-box{width:92vw;height:88vh;background:#fff;border-radius:10px;display:flex;flex-direction:column;overflow:hidden}
 .pv-head{display:flex;gap:8px;align-items:center;padding:6px 10px;border-bottom:1px solid #e5e7eb;font-size:13px;color:#374151}
 .pv-head span{flex:1} .pv-head button{padding:4px 12px;font-size:13px}
 #pv-frame{flex:1;border:0;width:100%;background:#fff}
</style></head><body>
<h1>qwen4-infer · Qwen4-35B-A3B on Radeon 890M</h1>
<div id="log"></div>
<div id="bar">
 <textarea id="input" placeholder="输入消息，Enter 发送，Shift+Enter 换行"></textarea>
 <select id="effort"><option value="off">思考: 关</option><option value="low" selected>思考: 低</option>
  <option value="high">思考: 高</option><option value="xhigh">思考: 最高</option></select>
 <button id="send">发送</button><button id="clear">清空</button>
</div>
<div id="pv" hidden><div class="pv-box">
 <div class="pv-head"><span>HTML 预览（沙盒：脚本可运行，不能访问本页面）</span>
  <button id="pv-reload">重新运行</button><button id="pv-close">关闭 (Esc)</button></div>
 <iframe id="pv-frame" sandbox="allow-scripts allow-modals allow-forms allow-popups"></iframe>
</div></div>
<script>
const log=document.getElementById('log'),input=document.getElementById('input');
const pv=document.getElementById('pv'),frame=document.getElementById('pv-frame');
let history=[],busy=false,pvSrc='';
function add(cls){const d=document.createElement('div');d.className='msg '+cls;log.appendChild(d);return d;}
function el(tag,cls,text){const e=document.createElement(tag);if(cls)e.className=cls;if(text!=null)e.textContent=text;return e;}

// Splits a reply into text parts and fenced code blocks (```lang ... ```).
// A fence that is not closed yet (still streaming) runs to the end.
function parse(text){
 const parts=[];let buf=[],code=null;
 for(const line of text.split('\n')){
  if(!code){
   const m=line.match(/^ {0,3}(`{3,}|~{3,})\s*([^`\s]*)/);
   if(m){if(buf.length)parts.push({text:buf.join('\n')});buf=[];code={fence:m[1],lang:m[2].toLowerCase(),lines:[]};}
   else buf.push(line);
  }else{
   const t=line.trim();
   if(t.length>=code.fence.length&&t[0]===code.fence[0]&&/^(`+|~+)$/.test(t)){parts.push(code);code=null;}
   else code.lines.push(line);
  }
 }
 if(code)parts.push(code);else if(buf.length)parts.push({text:buf.join('\n')});
 return parts;
}
function previewable(lang,src){
 if(['html','htm','xhtml','svg'].includes(lang))return true;
 return (!lang||lang==='xml')&&/^\s*<(!doctype html|html|svg)\b/i.test(src);
}
function render(container,text){
 container.textContent='';
 for(const p of parse(text)){
  if(p.text!==undefined){const t=p.text.replace(/^\n+|\n+$/g,'');if(t.trim())container.append(el('div','txt',t));continue;}
  const src=p.lines.join('\n'),box=el('div','code'),head=el('div','code-head'),pre=el('pre');
  head.append(el('span','lang',p.lang||'code'));
  if(previewable(p.lang,src)){const b=el('button','pv-btn','预览');b.onclick=()=>preview(src);head.append(b);}
  const c=el('button',null,'复制');c.onclick=()=>copy(src,c);head.append(c);
  pre.append(el('code',null,src));box.append(head,pre);container.append(box);
 }
}
function preview(src){pvSrc=src;frame.srcdoc=src;pv.hidden=false;}
function closePreview(){pv.hidden=true;frame.srcdoc='';}
async function copy(text,btn){
 try{await navigator.clipboard.writeText(text);}
 catch(e){const t=el('textarea');t.value=text;document.body.append(t);t.select();document.execCommand('copy');t.remove();}
 btn.textContent='已复制';setTimeout(()=>{btn.textContent='复制';},1200);
}
document.getElementById('pv-close').onclick=closePreview;
document.getElementById('pv-reload').onclick=()=>{frame.srcdoc='';setTimeout(()=>{frame.srcdoc=pvSrc;},0);};
pv.addEventListener('click',e=>{if(e.target===pv)closePreview();});
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&!pv.hidden)closePreview();});

async function send(){
 const text=input.value.trim(); if(!text||busy) return; busy=true; input.value='';
 add('user').textContent=text; history.push({role:'user',content:text});
 const box=add('assistant'), det=document.createElement('details'), sum=document.createElement('summary'),
       think=document.createElement('div'), body=el('div','body'), stats=document.createElement('div');
 sum.textContent='思考过程'; det.append(sum,think); stats.className='stats'; box.append(det,body,stats);
 let reasoning='',content='';
 try{
  const res=await fetch('/v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({messages:history,stream:true,reasoning_effort:document.getElementById('effort').value})});
  const reader=res.body.getReader(),dec=new TextDecoder(); let buf='';
  for(;;){const {done,value}=await reader.read(); if(done) break; buf+=dec.decode(value,{stream:true});
   let i; while((i=buf.indexOf('\n\n'))>=0){const line=buf.slice(0,i).trim(); buf=buf.slice(i+2);
    if(!line.startsWith('data:')) continue; const data=line.slice(5).trim(); if(data==='[DONE]') continue;
    const j=JSON.parse(data), d=(j.choices&&j.choices[0].delta)||{};
    if(d.reasoning_content){reasoning+=d.reasoning_content; think.textContent=reasoning;}
    if(d.content){content+=d.content; render(body,content);}
    if(j.timings) stats.textContent=`prompt ${j.timings.prompt_n} tok (${j.timings.prompt_per_second.toFixed(1)} tok/s) · `+
      `生成 ${j.timings.predicted_n} tok (${j.timings.predicted_per_second.toFixed(1)} tok/s)`;
    window.scrollTo(0,document.body.scrollHeight);}}
 }catch(e){stats.textContent='出错: '+e;}
 if(!reasoning) det.remove();
 history.push({role:'assistant',content:content,reasoning_content:reasoning}); busy=false;
}
document.getElementById('send').onclick=send;
document.getElementById('clear').onclick=()=>{history=[];log.innerHTML='';};
input.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();send();}});
</script></body></html>
)HTML";

}  // namespace qwen4
