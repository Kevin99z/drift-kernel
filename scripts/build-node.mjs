import {existsSync,mkdirSync,statSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {dirname,resolve} from 'node:path';
import {execFileSync} from 'node:child_process';
const root=resolve(dirname(fileURLToPath(import.meta.url)),'..');
const sources=['src/kernel.cpp','src/dynamics.cpp','src/boost.cpp','src/contact.cpp','src/race.cpp','bindings/node/addon.cpp'];
const output=resolve(root,'build/drift_kernel.node');
const include=process.env.NODE_INCLUDE_DIR??[resolve(dirname(process.execPath),'../include/node'),'/opt/homebrew/include/node','/usr/include/node'].find(p=>existsSync(resolve(p,'node_api.h')));
if(!include)throw new Error('Set NODE_INCLUDE_DIR to the directory containing node_api.h');
const compiler=process.env.CXX??(process.platform==='darwin'&&existsSync('/Library/Developer/CommandLineTools/usr/bin/clang++')?'/Library/Developer/CommandLineTools/usr/bin/clang++':'c++');
mkdirSync(resolve(root,'build'),{recursive:true});
if(!existsSync(output)||[...sources,'include/driftkernel/kernel.hpp','include/driftkernel/race.hpp','bindings/race_io.hpp',...['base','types','dynamics','boost','contact','step'].map(n=>`include/driftkernel/core/${n}.hpp`),'scripts/build-node.mjs'].some(p=>statSync(resolve(root,p)).mtimeMs>statSync(output).mtimeMs)){
 execFileSync(compiler,['-std=c++17','-O2','-ffp-contract=off','-fPIC','-Wall','-Wextra','-pedantic','-shared',...(process.platform==='darwin'?['-undefined','dynamic_lookup']:[]),'-I',resolve(root,'include'),'-I',include,...sources.map(p=>resolve(root,p)),'-o',output],{stdio:'inherit'});
}
console.log(output);
