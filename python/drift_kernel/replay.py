"""Standalone top-down replay; recorded native states and geometry share metres."""
from pathlib import Path
import json
import math


def frame(state, info, action=None):
    return {'x': state['position']['x'], 'z': state['position']['z'], 'heading': state['heading'],
            'speed': (state['velocity']['x'] ** 2 + state['velocity']['z'] ** 2) ** .5 * 3.6,
            'time': info['elapsed_seconds'], 'phase': state['phase'], 'gauge': state['nitroGauge'],
            'pending': state['nitroPending'], 'stock': state['nitroStock'],
            'nitro': state['boostRemaining'], 'small': state['smallBoostRemaining'],
            'small_ready': state['smallBoostReadyRemaining'], 'action': action}


def replay_vehicle(collider):
    size=collider.get('size')
    if (not isinstance(size,(list,tuple)) or len(size)!=3 or
            any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<=0 for v in size)):
        raise ValueError('Replay requires positive finite native collider dimensions')
    return {'width':float(size[0]),'length':float(size[2]),'units':'metres'}


def save_replay(path, course, frames, summary, *, collider):
    vehicle=replay_vehicle(collider)
    payload={'centerline':course.centerline.tolist(),'inner':course.inner.tolist(),
             'outer':course.outer.tolist(),'frames':frames,'summary':summary,
             'vehicle':vehicle,'course':{'road_width':2*course.half_width,'units':'metres'}}
    render_replay(path,payload)


def render_replay(path,payload,*,collider=None,road_width=None):
    """Re-render stored geometry; legacy files need explicit original dimensions."""
    payload=dict(payload)
    if collider is not None:payload['vehicle']=replay_vehicle(collider)
    if road_width is not None:payload['course']={'road_width':road_width,'units':'metres'}
    if 'vehicle' not in payload or 'course' not in payload:
        raise ValueError('Legacy replay requires its original collider and road_width')
    width=payload['course']['road_width']
    if isinstance(width,bool) or not isinstance(width,(int,float)) or not math.isfinite(width) or width<=0:
        raise ValueError('Replay road width must be positive and finite')
    vehicle=payload['vehicle']
    replay_vehicle({'size':[vehicle['width'],1.,vehicle['length']]})
    encoded=json.dumps(payload,allow_nan=False).replace('<','\\u003c')
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.with_suffix('.json').write_text(json.dumps(payload,allow_nan=False,indent=2),encoding='utf-8')
    path.write_text(VIEWER.replace('PAYLOAD',encoded),encoding='utf-8')


VIEWER='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DriftKernel · Planar training replay</title>
<style>
body{margin:0;background:#142329;color:#e5f5ed;font:16px system-ui;display:grid;grid-template-columns:1fr 310px;height:100vh}
canvas{width:100%;height:100%;min-width:0}aside{padding:24px;background:#1d3036;overflow:auto}
h1{font-size:24px}button,select{background:#8de2c7;border:0;border-radius:6px;padding:9px;color:#142329;margin:4px}
input[type=range]{width:100%}pre{white-space:pre-wrap;font:14px ui-monospace;line-height:1.6}.muted{color:#9cb4b8}
@media(max-width:700px){body{grid-template-columns:1fr;grid-template-rows:65vh auto}}
</style>
<canvas id="map"></canvas><aside><h1>DriftKernel</h1><p class="muted">3D C++ physics · metre-scale replay</p>
<button id="play">Pause</button><select id="rate" aria-label="Playback speed"><option value="1">1×</option><option value="2">2×</option><option value="4">4×</option><option value="8">8×</option></select>
<div><button id="overview">Full map</button><button id="follow">Follow</button>
<select id="zoom" aria-label="Map zoom"><option value="1">Zoom 1×</option><option value="4">Zoom 4×</option><option value="8" selected>Zoom 8×</option><option value="16">Zoom 16×</option></select></div>
<input id="seek" aria-label="Replay position" type="range" min="0" step="1">
<pre id="scale"></pre><pre id="hud"></pre><pre id="summary"></pre></aside>
<script>
const data=PAYLOAD;
const canvas=document.getElementById('map'),ctx=canvas.getContext('2d'),seek=document.getElementById('seek');
const hud=document.getElementById('hud'),zoom=document.getElementById('zoom');
const xs=data.outer.map(p=>p[0]),zs=data.outer.map(p=>p[1]);
const bounds={minX:Math.min(...xs),maxX:Math.max(...xs),minZ:Math.min(...zs),maxZ:Math.max(...zs)};
let i=0,playing=true,last=0,clock=0,following=true;
seek.max=Math.max(0,data.frames.length-1);
document.getElementById('summary').textContent=JSON.stringify(data.summary,null,2);
document.getElementById('play').onclick=()=>{playing=!playing;document.getElementById('play').textContent=playing?'Pause':'Play'};
document.getElementById('overview').onclick=()=>{following=false;zoom.value='1';draw()};
document.getElementById('follow').onclick=()=>{following=true;zoom.value='8';draw()};
zoom.onchange=draw;
seek.oninput=()=>{i=+seek.value;clock=data.frames[i]?.time||0;draw()};
function draw(){
 const ratio=devicePixelRatio||1,w=canvas.clientWidth,h=canvas.clientHeight;
 if(canvas.width!==Math.round(w*ratio)||canvas.height!==Math.round(h*ratio)){canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio)}
 ctx.setTransform(ratio,0,0,ratio,0,0);ctx.fillStyle='#304f48';ctx.fillRect(0,0,w,h);
 const fit=Math.max(.001,Math.min(Math.max(1,w-60)/(bounds.maxX-bounds.minX),Math.max(1,h-60)/(bounds.maxZ-bounds.minZ)));
 const scale=fit*(+zoom.value),f=data.frames[i];
 const center=following&&f?[f.x,f.z]:[(bounds.minX+bounds.maxX)/2,(bounds.minZ+bounds.maxZ)/2];
 const P=p=>[w/2+(p[0]-center[0])*scale,h/2-(p[1]-center[1])*scale];
 const poly=(points,color)=>{ctx.beginPath();points.forEach((p,j)=>{const q=P(p);j?ctx.lineTo(...q):ctx.moveTo(...q)});ctx.closePath();ctx.fillStyle=color;ctx.fill()};
 poly(data.outer,'#69747b');poly(data.inner,'#304f48');
 for(const ring of [data.inner,data.outer]){
  ctx.beginPath();ring.forEach((p,j)=>{const q=P(p);j?ctx.lineTo(...q):ctx.moveTo(...q)});
  ctx.closePath();ctx.strokeStyle='#cedb90';ctx.lineWidth=2;ctx.stroke();
 }
 ctx.beginPath();data.centerline.forEach((p,j)=>{const q=P(p);j?ctx.lineTo(...q):ctx.moveTo(...q)});
 ctx.closePath();ctx.setLineDash([8,8]);ctx.strokeStyle='#bac8c6';ctx.lineWidth=1;ctx.stroke();ctx.setLineDash([]);
 ctx.beginPath();data.frames.slice(0,i+1).forEach((f,j)=>{const q=P([f.x,f.z]);j?ctx.lineTo(...q):ctx.moveTo(...q)});
 ctx.strokeStyle='#79f0d0';ctx.lineWidth=2;ctx.stroke();
 const vehicle=data.vehicle,road=data.course.road_width;
 document.getElementById('scale').textContent=`Road: ${road.toFixed(1)}m\nVehicle: ${vehicle.width.toFixed(2)} × ${vehicle.length.toFixed(2)}m\nRoad / vehicle width: ${(road/vehicle.width).toFixed(1)}\nDisplay: ${scale.toFixed(2)} px/m`;
 if(!f)return;
 const q=P([f.x,f.z]),carWidth=vehicle.width*scale,carLength=vehicle.length*scale;
 ctx.save();ctx.translate(...q);ctx.rotate(f.heading);ctx.fillStyle='#ffcd69';
 ctx.fillRect(-carWidth/2,-carLength/2,carWidth,carLength);
 if(f.nitro>0||f.small>0){
  ctx.fillStyle=f.nitro>0?'#ff5b55':'#61caff';ctx.beginPath();
  ctx.moveTo(-carWidth*.3,carLength/2);ctx.lineTo(carWidth*.3,carLength/2);ctx.lineTo(0,carLength);ctx.fill();
 }
 ctx.fillStyle='#1b323d';ctx.fillRect(-carWidth*.3,-carLength*.35,carWidth*.6,carLength*.2);ctx.restore();
 seek.value=i;
 hud.textContent=`${f.time.toFixed(2)} s\n${f.speed.toFixed(1)} km/h\nDrift: ${f.phase}\nNitrogen: ${f.stock} · active ${f.nitro.toFixed(2)}s\nSmall boost: ${f.small.toFixed(2)}s\nReady window: ${f.small_ready.toFixed(2)}s\nEffective action: ${JSON.stringify(f.action)}`;
}
function tick(t){
 if(last&&playing&&data.frames.length){
  clock+=(t-last)/1000*(+document.getElementById('rate').value);
  if(clock>data.frames.at(-1).time){clock=0;i=0}
  while(i+1<data.frames.length&&data.frames[i+1].time<=clock)i++;
 }
 last=t;draw();requestAnimationFrame(tick);
}
requestAnimationFrame(tick);
</script>'''
