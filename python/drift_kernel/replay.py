"""Standalone top-down replay; it displays recorded native states, not a new solver."""
from pathlib import Path
import json


def frame(state, info, action=None):
    return {'x': state['position']['x'], 'z': state['position']['z'], 'heading': state['heading'],
            'speed': (state['velocity']['x'] ** 2 + state['velocity']['z'] ** 2) ** .5 * 3.6,
            'time': info['elapsed_seconds'], 'phase': state['phase'], 'gauge': state['nitroGauge'],
            'pending': state['nitroPending'], 'stock': state['nitroStock'],
            'nitro': state['boostRemaining'], 'small': state['smallBoostRemaining'],
            'small_ready': state['smallBoostReadyRemaining'], 'action': action}


def save_replay(path, course, frames, summary):
    payload = {'centerline': course.centerline.tolist(), 'inner': course.inner.tolist(),
               'outer': course.outer.tolist(), 'frames': frames, 'summary': summary}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix('.json').write_text(json.dumps(payload, allow_nan=False, indent=2), encoding='utf-8')
    encoded = json.dumps(payload, allow_nan=False).replace('<', '\\u003c')
    template = '''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DriftKernel · Planar training replay</title>
<style>body{margin:0;background:#142329;color:#e5f5ed;font:16px system-ui;display:grid;grid-template-columns:1fr 310px;height:100vh}canvas{width:100%;height:100%;min-width:0}aside{padding:24px;background:#1d3036;overflow:auto}h1{font-size:24px}button,select{background:#8de2c7;border:0;border-radius:6px;padding:9px;color:#142329;margin:4px}input{width:100%}pre{white-space:pre-wrap;font:14px ui-monospace;line-height:1.6}.muted{color:#9cb4b8}@media(max-width:700px){body{grid-template-columns:1fr;grid-template-rows:65vh auto}}</style>
<canvas id="map"></canvas><aside><h1>DriftKernel</h1><p class="muted">3D C++ physics · planar course replay</p><button id="play">Pause</button><select id="rate"><option value="1">1×</option><option value="2">2×</option><option value="4">4×</option><option value="8">8×</option></select><input id="seek" type="range" min="0" step="1"><pre id="hud"></pre><pre id="summary"></pre></aside>
<script>const data=PAYLOAD;const canvas=document.getElementById('map'),ctx=canvas.getContext('2d'),seek=document.getElementById('seek'),hud=document.getElementById('hud');let i=0,playing=true,last=0,clock=0;seek.max=Math.max(0,data.frames.length-1);document.getElementById('summary').textContent=JSON.stringify(data.summary,null,2);document.getElementById('play').onclick=()=>{playing=!playing;document.getElementById('play').textContent=playing?'Pause':'Play'};seek.oninput=()=>{i=+seek.value;clock=data.frames[i]?.time||0;draw()};
function draw(){const ratio=devicePixelRatio||1,w=canvas.clientWidth,h=canvas.clientHeight;canvas.width=w*ratio;canvas.height=h*ratio;ctx.scale(ratio,ratio);ctx.fillStyle='#304f48';ctx.fillRect(0,0,w,h);const scale=Math.min((w-60)/340,(h-60)/540);const P=p=>[w/2+p[0]*scale,h/2-p[1]*scale];const poly=(points,color)=>{ctx.beginPath();points.forEach((p,j)=>{const q=P(p);j?ctx.lineTo(...q):ctx.moveTo(...q)});ctx.closePath();ctx.fillStyle=color;ctx.fill()};poly(data.outer,'#69747b');poly(data.inner,'#304f48');for(const ring of [data.inner,data.outer]){ctx.beginPath();ring.forEach((p,j)=>{const q=P(p);j?ctx.lineTo(...q):ctx.moveTo(...q)});ctx.closePath();ctx.strokeStyle='#cedb90';ctx.lineWidth=2;ctx.stroke()}ctx.beginPath();data.centerline.forEach((p,j)=>{const q=P(p);j?ctx.lineTo(...q):ctx.moveTo(...q)});ctx.closePath();ctx.setLineDash([8,8]);ctx.strokeStyle='#bac8c6';ctx.lineWidth=1;ctx.stroke();ctx.setLineDash([]);ctx.beginPath();data.frames.slice(0,i+1).forEach((f,j)=>{const q=P([f.x,f.z]);j?ctx.lineTo(...q):ctx.moveTo(...q)});ctx.strokeStyle='#79f0d0';ctx.lineWidth=2;ctx.stroke();const f=data.frames[i];if(!f)return;const q=P([f.x,f.z]);ctx.save();ctx.translate(...q);ctx.rotate(f.heading);ctx.fillStyle='#ffcd69';ctx.fillRect(-5,-9,10,18);if(f.nitro>0||f.small>0){ctx.fillStyle=f.nitro>0?'#ff5b55':'#61caff';ctx.beginPath();ctx.moveTo(-3,9);ctx.lineTo(3,9);ctx.lineTo(0,22);ctx.fill()}ctx.fillStyle='#1b323d';ctx.fillRect(-3,-6,6,4);ctx.restore();seek.value=i;hud.textContent=`${f.time.toFixed(2)} s\n${f.speed.toFixed(1)} km/h\nDrift: ${f.phase}\nNitrogen: ${f.stock} · active ${f.nitro.toFixed(2)}s\nSmall boost: ${f.small.toFixed(2)}s\nReady window: ${f.small_ready.toFixed(2)}s\nEffective action: ${JSON.stringify(f.action)}`}
function tick(t){if(last&&playing&&data.frames.length){clock+=(t-last)/1000*(+document.getElementById('rate').value);if(clock>data.frames.at(-1).time){clock=0;i=0}while(i+1<data.frames.length&&data.frames[i+1].time<=clock)i++}last=t;draw();requestAnimationFrame(tick)}requestAnimationFrame(tick);</script>'''
    path.write_text(template.replace('PAYLOAD', encoded), encoding='utf-8')
