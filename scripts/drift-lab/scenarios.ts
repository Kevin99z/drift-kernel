import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {inputs,labRoot,type Scenario} from './reference';
import {createInitialState,DEFAULT_PARAMETERS,step} from '@drift-lab/physics/model';
import {TrackWorld} from '@drift-lab/track/world';
export const flatScenarios:Scenario[]=[
  {name:'straight terminal speed',inputs:inputs(1800)},
  {name:'steering and reverse',inputs:[...inputs(300),...inputs(120,{steer:1}),...inputs(120,{steer:-1}),...inputs(900,{brake:true})]},
  {name:'drift release, countersteer and manual boost',parameters:{...DEFAULT_PARAMETERS,autoSmallBoost:0},inputs:[...inputs(300),...inputs(25,{drift:true,steer:1}),...inputs(60,{steer:1}),...inputs(50,{drift:true,steer:-1}),...inputs(5),...inputs(1,{smallBoost:true}),...inputs(10),...inputs(1,{smallBoost:true}),...inputs(150)]},
  {name:'nitro chaining and brake interruption',state:{...createInitialState(),nitroStock:2},inputs:[...inputs(1200,{boost:true}),...inputs(120,{boost:true,smallBoost:true,brake:true})]},
  {name:'airborne gravity, pitch and landing',state:{...createInitialState(),height:12,verticalVelocity:9,grounded:false,pitch:.3,targetPitch:.3,velocity:{x:12,z:40},yawRate:.4},inputs:[...inputs(120,{steer:1,drift:true,boost:true}),...inputs(120,{brake:true})]},
  {name:'three-dimensional ramp takeoff',parameters:{...DEFAULT_PARAMETERS,terrainMode:1},state:{...createInitialState(),position:{x:0,z:55},velocity:{x:0,z:55}},inputs:inputs(150)},
 ];
function quad(x0:number,x1:number,z0:number,z1:number,y0=0,y1=y0){return [x0,y0,z0,x0,y1,z1,x1,y1,z1,x0,y0,z0,x1,y1,z1,x1,y0,z0];}
 const plane=quad(-100,100,-100,200);
export const nativeScenarios:Scenario[]=[
  {name:'original four-ray support and ground gravity',triangles:plane,layers:[{offset:0,count:18,layer:13}],state:{...createInitialState(),trackHeight:0},inputs:inputs(240)},
  {name:'inclined road, crest separation and landing',triangles:[...quad(-20,20,-30,0),...quad(-20,20,0,30,0,6),...quad(-20,20,30,130,-4,-4)],layers:[{offset:0,count:54,layer:13}],state:{...createInitialState(),trackHeight:0,position:{x:0,z:-15},velocity:{x:0,z:45}},inputs:inputs(240)},
  {name:'tilted airborne body and partial wheel support',triangles:quad(-10,10,-30,30),layers:[{offset:0,count:18,layer:13}],state:{...createInitialState(),trackHeight:0,position:{x:9.7,z:0},height:3,grounded:false,pitch:.23,roll:.17,targetPitch:.23,verticalVelocity:-8,velocity:{x:0,z:5}},inputs:inputs(90)},
  {name:'eight-ray collision and elastic wall response',triangles:[...plane,-15,0,10,15,5,10,15,0,10,-15,0,10,-15,5,10,15,5,10],layers:[{offset:0,count:18,layer:13},{offset:18,count:18,layer:14}],state:{...createInitialState(),trackHeight:0,velocity:{x:0,z:45}},inputs:inputs(90)},
 ];
export function canalScenario():Scenario{
 const meta=JSON.parse(readFileSync(resolve(labRoot,'public/tracks/canal.json'),'utf8'));
 const buffer=readFileSync(resolve(labRoot,'public/tracks',meta.geometry));
 const f=new Float32Array(buffer.buffer,buffer.byteOffset,buffer.byteLength/4),r=meta.ranges.collision;
 const triangles=Array.from(f.subarray(r.offset,r.offset+r.count));
 const world=new TrackWorld(new Float64Array(triangles),meta.spawn,undefined,meta.collisionPolicy?.assistRanges,meta.collisionLayers);
 const state=world.place(createInitialState());state.velocity={x:-40,z:0};
 return {name:'original canal collision mesh at spawn',state,triangles,layers:meta.collisionLayers,assistRanges:meta.collisionPolicy?.assistRanges,inputs:inputs(180)};
}
export function doubleBoostScenario(auto:boolean):Scenario{
 const parameters={...DEFAULT_PARAMETERS,autoSmallBoost:auto?1:0};
 const prefix=[...inputs(600),...inputs(90,{drift:true,steer:1}),...inputs(12),...inputs(45,{drift:true,steer:-1})];
 // Locate the natural exit using the reference, then freeze the resulting input sequence.
 const candidate={name:'double',parameters,dt:1/120,inputs:[...prefix,...inputs(240)]};
 let s=createInitialState();let stop=0;
 for(let i=0;i<candidate.inputs.length;i++){s=step(s,candidate.inputs[i],parameters,1/120).state;if(i>=prefix.length&&s.phase==='grip'){stop=i+1;break;}}
 if(!stop)throw new Error('Double boost reference did not exit drift');
 return {name:auto?'automatic first and manual second boost':'two delayed manual boosts',parameters,dt:1/120,
  inputs:[...candidate.inputs.slice(0,stop),...inputs(auto?60:180),...inputs(1,{smallBoost:true}),...inputs(15,{smallBoost:true}),...inputs(1),...inputs(1,{smallBoost:true}),...inputs(120)]};
}
export function seededScenario(seed:number):Scenario{
 let rng=seed>>>0;const random=()=>{rng=(Math.imul(rng,1664525)+1013904223)>>>0;return rng/4294967296;};
 const actions=inputs(240);for(let group=0;group<50;group++){
  const action={steer:(Math.floor(random()*3)-1) as -1|0|1,drift:random()<.5,boost:random()<.6,smallBoost:random()<.25,brake:random()<.15};actions.push(...inputs(12,action));
 }
 return {name:`seeded input ${seed}`,state:{...createInitialState(),nitroStock:2},inputs:actions};
}

// The first release is partial. The pet command must wait for the kart,
// then a brake interrupts it. The final drift builds the next charge.
export function equipmentScenario():Scenario {
 const parameters:NonNullable<Scenario["parameters"]>={...DEFAULT_PARAMETERS,kartExceed:3,petExceed:2,petStartPower:.15};
 const state={...createInitialState(),kartExceedGauge:.4,petExceedStock:6,petExceedLock:0,startBoostRemaining:.5};
 return {name:'kart and pet exceed, brake and recharge',parameters,state,dt:1/50,
  inputs:[...inputs(75),...inputs(1,{boostCommands:['kartExceed','petExceed']}),
          ...inputs(40),...inputs(1,{boostCommands:['petExceed']}),...inputs(5),
          ...inputs(1,{brake:true,boostCommands:['brake']}),...inputs(100),
          ...inputs(20,{steer:1,drift:true}),...inputs(35,{steer:1}),...inputs(100)]};
}

export function at50(scenarios:Scenario[]):Scenario[]{
 return scenarios.map(s=>({...s,dt:1/50,name:s.name+' @50 Hz'}));
}
