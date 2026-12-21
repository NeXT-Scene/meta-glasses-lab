"use strict";
const $ = id => document.getElementById(id);
const video = $("video"), view = $("view"), ctx = view.getContext("2d");
const frame = document.createElement("canvas"), pen = frame.getContext("2d");
const map = document.createElement("canvas");
map.width = map.height = 64;
const memory = new Map();
let cfg, source = "sample", picture, fileURL, inputVersion = 0, run, last;
const active = () => !!run;
const target = () => cfg.labels[Number($("target").value)-1];
function note(message="") { $("notice").textContent=message; }
function loadImage(url) {
  const img = new Image();
  img.src=url;
  return img.decode().then(()=>img);
}
function capture(image) {
  const w=image.videoWidth || image.naturalWidth, h=image.videoHeight || image.naturalHeight;
  const ratio=Math.min(1,800/Math.max(w,h));
  frame.width=Math.round(w*ratio);
  frame.height=Math.round(h*ratio);
  pen.drawImage(image,0,0,frame.width,frame.height);
}
function paint(result) {
  view.width=frame.width;
  view.height=frame.height;
  const w=view.width,h=view.height;
  ctx.drawImage(frame,0,0);
  $("legend").hidden=!(result?.heat && $("overlay").checked);
  if (!$("legend").hidden) {
    const m=map.getContext("2d"), pixels=m.createImageData(64,64);
    result.heat.forEach((v,i)=>pixels.data.set([22+.9*v,65+.67*v,187-.42*v,150],4*i));
    m.putImageData(pixels,0,0);
    ctx.drawImage(map,0,0,w,h);
  }
  for (const item of result?.items || []) {
    const [x,y,r,b]=item.box.map((v,i)=>v*(i%2?h:w));
    const label=item.name+" "+Math.round(item.score*100)+"%";
    ctx.lineWidth=item.id===result.focus?3:1.5;
    ctx.strokeStyle=ctx.fillStyle=item.id===result.focus?"#cafa84":"#fffbe6";
    ctx.strokeRect(x,y,r-x,b-y);
    ctx.font="bold "+Math.max(13,w/41)+"px sans-serif";
    const width=ctx.measureText(label).width+12, height=Math.max(23,w/25);
    const left=Math.min(w-width,x),top=y<height?y:y-height;
    ctx.fillRect(left,top,width,height);
    ctx.fillStyle="#14241b";
    ctx.fillText(label,left+6,top+height*.72);
  }
}
function row(parent,name,label,value,focus=false) {
  const btn=document.createElement("button"), small=document.createElement("small");
  btn.className="row"+(focus?" focus":"");
  small.textContent=value;
  btn.append(label,small);
  btn.onclick=()=>{
    $("target").value=String(cfg.labels.indexOf(name)+1);
    $("answer").textContent="";
    render();
  };
  $(parent).append(btn);
}
function render() {
  const selected=target(), items=last?.items || [];
  const focused=items.find(d=>d.id===last.focus);
  const best=selected && focused?.name!==selected?items.find(d=>d.name===selected):focused;
  $("count").textContent=items.length+" 个";
  $("items").replaceChildren();
  $("history").replaceChildren();
  for (const item of items) {
    row("items",item.name,item.name+"　#"+item.id,Math.round(item.score*100)+"%",item.id===best?.id);
  }
  for (const [name,record] of [...memory].reverse().slice(0,8)) {
    row("history",name,record.hint,record.time);
  }
  if (!memory.size) $("history").append("暂无观察记录");
  const prior=memory.get(selected);
  $("hint").textContent=best?.hint || (selected && prior?"上次看到 · "+prior.hint:
    active()?(selected?"正在寻找"+selected:"正在观察"):"等待识别");
  $("sub").textContent=best?"当前画面 · 置信度 "+Math.round(best.score*100)+"%":
    (selected && prior?prior.time+" · 当前未确认":active()?"等待连续两帧确认":"选择画面后点击开始识别");
  $("sync").textContent=last?.sent && best?.hint===last.sent?"已投送":"本机";
}
function stop(message="已停止") {
  const previous=run;
  run=null;
  clearTimeout(previous?.timer);
  clearTimeout(previous?.expiry);
  previous?.socket?.close();
  previous?.stream?.getTracks().forEach(t=>t.stop());
  video.pause();
  video.srcObject=null;
  last=null;
  $("state").textContent=message;
  $("stats").textContent="YOLOX-Tiny　 /　MiDaS";
  $("start").textContent="开始识别";
  $("output").disabled=false;
  $("legend").hidden=true;
  if (source==="camera" || source==="adb") {
    ctx.clearRect(0,0,view.width,view.height);
    frame.width=0;
  } else if (frame.width) paint();
  render();
}
function fail(message) {
  stop("已暂停");
  note(message);
}
function resetInput() {
  stop("待识别");
  inputVersion++;
  picture=null;
  if (fileURL) URL.revokeObjectURL(fileURL);
  fileURL=null;
  video.onended=video.onloadeddata=video.onerror=null;
  video.removeAttribute("src");
  video.load();
  $("file").value="";
  ctx.clearRect(0,0,view.width,view.height);
  frame.width=0;
  note();
}
async function sample(name) {
  resetInput();
  const version=inputVersion;
  $("start").disabled=true;
  for (const id of ["coffee","chelsea"]) $(id).classList.toggle("active",id===name);
  try {
    const img=await loadImage("../sample/"+name);
    if (version!==inputVersion) return;
    picture=img;
    capture(img);
    paint();
    $("start").disabled=!cfg.ready;
    if (!cfg.ready) note("请先运行空间助手安装脚本，再刷新本页。");
  } catch {
    if (version===inputVersion) fail("样例缺失，请运行 python -m apps.spatial_ai.assets");
  }
}
function choose(mode) {
  resetInput();
  source=mode;
  $("samples").hidden=mode!=="sample";
  $("picker").hidden=mode!=="file";
  $("device").textContent=mode==="camera"?"本机摄像头":mode==="adb"?"Pixel · Visor":"";
  for (const el of $("modes").children) el.classList.toggle("selected",el.dataset.source===mode);
  $("start").disabled=!cfg.ready || mode==="file" || (mode==="adb"&&!cfg.adb);
  if (mode==="sample") sample("coffee");
  if (mode==="adb"&&!cfg.adb) note("请连接已授权的 Pixel，设置 SPATIAL_ADB_SERIAL 后重新启动服务。");
  if (mode==="file") note("选择 JPG、PNG、WebP 图片或浏览器可播放的视频。");
}
$("file").onchange=async e=>{
  const file=e.target.files[0];
  if (!file) return;
  resetInput();
  const version=inputVersion;
  $("start").disabled=true;
  fileURL=URL.createObjectURL(file);
  if (file.type.startsWith("image/")) {
    try {
      const img=await loadImage(fileURL);
      if (version!==inputVersion) return;
      picture=img;
      capture(img);
      paint();
      $("start").disabled=!cfg.ready;
    } catch { if (version===inputVersion) fail("无法打开图片。"); }
  } else {
    video.onloadeddata=()=>{
      if (version!==inputVersion) return;
      capture(video);
      paint();
      $("start").disabled=!cfg.ready;
    };
    video.onerror=()=>fail("无法解码视频，请尝试 MP4 / H.264。");
    video.onended=()=>stop("播放完毕");
    video.src=fileURL;
  }
  note(file.name);
};
function send(r) {
  if (r!==run || r.socket.readyState!==WebSocket.OPEN) return;
  const options=new Uint8Array([Number($("target").value),Number($("depth").checked)]);
  r.start=performance.now();
  if (source==="adb") return r.socket.send(options);
  capture(picture || video);
  frame.toBlob(blob=>{
    if (r!==run) return;
    if (!blob) return fail("无法编码当前帧。");
    r.socket.send(new Blob([options,blob]));
  },"image/jpeg",.89);
}
async function receive(r,event) {
  if (r!==run) return;
  const data=JSON.parse(event.data);
  if (data.error) return fail(data.error);
  if (data.ready) {
    $("state").textContent="模型预热中";
    send(r);
    return;
  }
  if (data.jpeg) {
    const img=await loadImage("data:image/jpeg;base64,"+data.jpeg);
    if (r!==run) return;
    capture(img);
  }
  const now=performance.now();
  const delay=now-r.start;
  if (delay<1200) {
    last=data;
    for (const item of [...data.items].reverse()) {
      memory.delete(item.name);
      memory.set(item.name,{hint:item.hint,time:new Date().toLocaleTimeString("zh-CN",{hour12:false})});
    }
    paint(data);
    render();
  } else {
    last=null;
    render();
    paint();
  }
  clearTimeout(r.expiry);
  r.expiry=setTimeout(()=>{ if (run===r) { last=null; render(); paint(); } },1500);
  r.times.push(now);
  if (r.times.length>15) r.times.shift();
  const fps=(r.times.length-1)*1000/(now-r.times[0]);
  $("stats").textContent=(fps>0?fps.toFixed(1)+" fps　":"")+"推理 "+data.ms+" ms";
  $("state").textContent=delay<1200?"●　识别中":"延迟过高";
  r.timer=setTimeout(()=>send(r),Math.max(0,(picture?400:66)-delay));
}
async function start() {
  if (active()) return stop();
  note();
  const r=run={times:[]};
  $("output").disabled=true;
  $("start").textContent="停止识别";
  $("state").textContent="连接中";
  try {
    if (source==="camera") {
      const stream=await navigator.mediaDevices.getUserMedia({audio:false,video:{width:960,height:540}});
      if (run!==r) return stream.getTracks().forEach(t=>t.stop());
      r.stream=stream;
      video.srcObject=stream;
      stream.getVideoTracks()[0].onended=()=>{if(run===r)stop("摄像头已关闭");};
    }
    if (source==="camera" || (source==="file"&&!picture)) {
      if (video.ended) video.currentTime=0;
      await video.play();
    }
    if (run!==r) return;
    const url=new URL("../live",location.href);
    url.protocol="ws:";
    const socket=r.socket=new WebSocket(url);
    socket.onopen=()=>socket.send(JSON.stringify({source:source==="adb"?"adb":"local",output:$("output").value}));
    socket.onmessage=e=>receive(r,e).catch(()=>{if (run===r) fail("处理画面失败，请检查视频格式。");});
    socket.onclose=()=>{if (run===r) fail("识别服务已断开，请在本机通过 localhost 或 127.0.0.1 访问。");};
  } catch { if (run===r) fail("无法读取画面，请检查摄像头权限或文件格式。"); }
}
$("clear").onclick=()=>{memory.clear();render();};
$("target").onchange=()=>{ $("answer").textContent=""; render(); };
$("search").onsubmit=event=>{
  event.preventDefault();
  const query=$("question").value.trim();
  const aliases={"咖啡杯":"杯子","水杯":"杯子","勺子":"勺子","汤匙":"勺子","电脑":"笔记本电脑","单车":"自行车","小猫":"猫","小狗":"狗","水瓶":"瓶子"};
  const names=[...cfg.labels,...Object.keys(aliases)].sort((a,b)=>b.length-a.length);
  const key=names.find(name=>query.includes(name));
  if (!key) {
    $("answer").textContent="暂不支持这个名称，请从上方类别中选择。";
    return;
  }
  const name=aliases[key] || key;
  $("answer").textContent="";
  $("target").value=String(cfg.labels.indexOf(name)+1);
  render();
  if (!active() && !memory.has(name)) $("answer").textContent="还没有"+name+"的记录，开始识别后可查找。";
};
$("overlay").onchange=()=>{if (frame.width) paint(last);};
$("depth").onchange=()=>{
  $("overlay").disabled=!$("depth").checked;
  if ($("overlay").disabled) $("overlay").checked=false;
  if (frame.width) paint(last);
};
$("start").onclick=start;
window.addEventListener("pagehide",()=>stop());
document.addEventListener("visibilitychange",()=>{if (document.hidden && active()) stop("已暂停");});
async function init() {
  cfg=await (await fetch("../config")).json();
  cfg.labels.forEach((name,i)=>$("target").add(new Option(name,i+1)));
  $("output").options[2].disabled=!cfg.adb;
  for (const button of $("modes").children) button.onclick=()=>choose(button.dataset.source);
  for (const id of ["coffee","chelsea"]) $(id).onclick=()=>sample(id);
  choose("sample");
}
init().catch(()=>note("初始化失败，请检查本地服务。"));
