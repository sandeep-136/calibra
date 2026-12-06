(function(){
var $=function(i){return document.getElementById(i)},S={preset:'over',n:500,seed:1,m:'platt'},cfg,R,rid=0,CUSTOM=false;
var SIZES=[100,500,2000,5000];
var COL={raw:'#c4452f',temperature:'#2563a8',platt:'#0f766e',isotonic:'#8a5a00'};
function esc(s){return String(s).replace(/[&<>"]/g,function(c){return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]})}
function short(k){return cfg.methods[k].split(' (')[0]}
function pct(v){return (v*100).toFixed(1)+'%'}
function chips(){
 $('presets').innerHTML=Object.keys(cfg.presets).map(function(k){return '<button type="button" class="chip'+(S.preset===k?' on':'')+'" data-k="'+k+'">'+esc(cfg.presets[k].label)+'</button>'}).join('');
 $('presets').querySelectorAll('.chip').forEach(function(b){b.onclick=function(){S.preset=b.dataset.k;CUSTOM=false;chips();load();bench()}});
 $('pdesc').textContent=cfg.presets[S.preset].about;
 $('sizes').innerHTML=SIZES.map(function(n){return '<button type="button" class="chip'+(S.n===n?' on':'')+'" data-k="'+n+'">'+n.toLocaleString()+'</button>'}).join('');
 $('sizes').querySelectorAll('.chip').forEach(function(b){b.onclick=function(){S.n=parseInt(b.dataset.k,10);CUSTOM=false;chips();load()}});
 $('methods').innerHTML=['temperature','platt','isotonic'].map(function(k){return '<button type="button" class="chip'+(S.m===k?' on':'')+'" data-k="'+k+'">'+esc(short(k))+'</button>'}).join('');
 $('methods').querySelectorAll('.chip').forEach(function(b){b.onclick=function(){S.m=b.dataset.k;chips();if(R)render()}})}
function draw(){var W=360,H=300,pl=32,pr=8,pt=8,pb=30;
 function X(v){return pl+v*(W-pl-pr)}function Y(v){return pt+(1-v)*(H-pt-pb)}
 var s='<svg viewBox="0 0 '+W+' '+H+'" role="img" aria-label="Reliability diagram: predicted probability against observed frequency">';
 [0,.25,.5,.75,1].forEach(function(v){s+='<line x1="'+X(0)+'" x2="'+X(1)+'" y1="'+Y(v)+'" y2="'+Y(v)+'" stroke="#e6ecea"/><line x1="'+X(v)+'" x2="'+X(v)+'" y1="'+Y(0)+'" y2="'+Y(1)+'" stroke="#e6ecea"/><text x="'+(pl-5)+'" y="'+(Y(v)+3)+'" font-size="9" text-anchor="end" fill="#5c6b70">'+Math.round(v*100)+'</text><text x="'+X(v)+'" y="'+(H-pb+13)+'" font-size="9" text-anchor="middle" fill="#5c6b70">'+Math.round(v*100)+'</text>'});
 s+='<line x1="'+X(0)+'" y1="'+Y(0)+'" x2="'+X(1)+'" y2="'+Y(1)+'" stroke="#14232b" stroke-dasharray="2 4"/>';
 var mx=1;['raw',S.m].forEach(function(k){R.curves[k].forEach(function(b){mx=Math.max(mx,b.n)})});
 ['raw',S.m].forEach(function(k){var c=R.curves[k];
  s+='<polyline fill="none" stroke="'+COL[k]+'" stroke-width="2" points="'+c.map(function(b){return X(b.mean_pred).toFixed(1)+','+Y(b.frac_pos).toFixed(1)}).join(' ')+'"/>';
  c.forEach(function(b){s+='<circle cx="'+X(b.mean_pred).toFixed(1)+'" cy="'+Y(b.frac_pos).toFixed(1)+'" r="'+(2.5+4*Math.sqrt(b.n/mx)).toFixed(1)+'" fill="'+COL[k]+'" fill-opacity=".55"/>'})});
 s+='<text x="'+((pl+W-pr)/2)+'" y="'+(H-4)+'" font-size="10" text-anchor="middle" fill="#5c6b70">predicted probability (%)</text><text transform="translate(9,'+((pt+H-pb)/2)+') rotate(-90)" font-size="10" text-anchor="middle" fill="#5c6b70">how often it happened (%)</text></svg>';
 $('chart').innerHTML=s;
 $('legend').innerHTML='<span><i class="sol" style="border-color:'+COL.raw+'"></i>raw scores</span><span><i class="sol" style="border-color:'+COL[S.m]+'"></i>'+esc(short(S.m))+'</span><span><i style="border-color:#14232b;border-top-style:dotted"></i>perfect</span>'}
function render(){var sc=R.scores,ks=['raw','temperature','platt','isotonic'];
 $('rnote').textContent='Fit on '+R.n_cal.toLocaleString()+' rows, measured on '+R.n_test.toLocaleString()+' different rows. Lower is better on all three scores.'+(R.note?' '+R.note:'');
 $('scores').innerHTML='<table><tr><th>Scores after</th><th class="n">ECE</th><th class="n">Brier</th><th class="n">Log loss</th></tr>'+ks.map(function(k){var x=sc[k];return '<tr><td>'+esc(cfg.methods[k])+'</td><td class="n">'+pct(x.ece)+'</td><td class="n">'+x.brier.toFixed(4)+'</td><td class="n">'+x.log_loss.toFixed(3)+'</td></tr>'}).join('')+'</table>';
 draw()}
function load(){var my=++rid;$('chart').innerHTML='<p class="muted">Simulating...</p>';
 fetch('/api/run?preset='+S.preset+'&n_cal='+S.n+'&seed='+S.seed).then(function(r){return r.json()}).then(function(r){if(my!==rid||r.detail)return;R=r;render()}).catch(function(){$('chart').innerHTML='<p class="err">Could not load. The free server may be waking up.</p>'})}
function bench(){fetch('/api/benchmark').then(function(r){return r.json()}).then(function(b){
 var ks=['raw','temperature','platt','isotonic'],d=b.by_preset[S.preset];
 var h='<p class="muted">Average ECE on '+b.n_test.toLocaleString()+' fresh test rows, over '+b.repeats+' repeated draws for each size. Setting: '+esc(cfg.presets[S.preset].label.toLowerCase())+'. Best in each row is bold.</p><div class="tblw"><table><tr><th>Fit rows</th>'+ks.map(function(k){return '<th class="n">'+esc(short(k).replace(' scaling','').replace(' regression','').replace('Raw scores','Raw'))+'</th>'}).join('')+'</tr>';
 b.sizes.forEach(function(n){var m=d[String(n)],best=Math.min.apply(null,ks.slice(1).map(function(k){return m[k]}));
  h+='<tr><td>'+n.toLocaleString()+'</td>'+ks.map(function(k){var t=pct(m[k]);return '<td class="n">'+(k!=='raw'&&m[k]===best?'<b>'+t+'</b>':t)+'</td>'}).join('')+'</tr>'});
 $('bench').innerHTML=h+'</table></div><p class="muted" style="margin-top:8px">Bold compares the three fixes only. A raw score can already be best, as in the well calibrated setting.</p>'}).catch(function(){$('bench').innerHTML='<p class="err">Benchmark unavailable.</p>'})}
$('ns').onclick=function(){S.seed=S.seed%9999+1;$('sd').textContent=S.seed;if(!CUSTOM)load()};
$('ex').onclick=function(){var s=1,rows=['score,label'];function rnd(){s=(s*1103515245+12345)%2147483648;return s/2147483648}
 for(var i=0;i<400;i++){var z=(rnd()+rnd()+rnd()-1.5)*3.2,y=rnd()<1/(1+Math.exp(-z))?1:0,p=1/(1+Math.exp(-2*z));rows.push(p.toFixed(4)+','+y)}
 $('up').value=rows.join('\n')};
$('go').onclick=function(){$('uo').innerHTML='<p class="muted">Running...</p>';
 fetch('/api/upload',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({text:$('up').value,seed:S.seed})}).then(function(r){return r.json().then(function(j){return {ok:r.ok,j:j}})}).then(function(o){
  if(!o.ok){$('uo').innerHTML='<p class="err">'+esc(typeof o.j.detail==='string'?o.j.detail:'Check the format: score,label per line.')+'</p>';return}
  CUSTOM=true;R=o.j;$('uo').innerHTML='<p class="muted">Done. Your rows are now shown in the diagram and table above.</p>';render();$('chart').scrollIntoView({behavior:'smooth',block:'start'})}).catch(function(){$('uo').innerHTML='<p class="err">Could not reach the server.</p>'})};
fetch('/api/config').then(function(r){return r.json()}).then(function(c){cfg=c;chips();load();bench()}).catch(function(){$('chart').innerHTML='<p class="err">The free server is waking up. Reload in a minute.</p>'});
})();
