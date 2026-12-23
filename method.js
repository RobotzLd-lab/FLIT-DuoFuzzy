(() => {
  'use strict';
  const root = document.getElementById('method');
  if (!root) return;
  const asset = new URL('assets/method/', document.currentScript.src);
  function start() {
    if (root.dataset.methodReady || !window.FLIT_METHOD_DATA) return;
    root.dataset.methodReady = 'true';
    const {scene, policy} = window.FLIT_METHOD_DATA;
    const {path, batch, queries, records} = scene;
    const ns = 'http://www.w3.org/2000/svg';
    const $ = s => root.querySelector(s);
    const $$ = s => [...root.querySelectorAll(s)];
    const zh = () => document.documentElement.lang.toLowerCase().startsWith('zh');
    const t = (en, cn) => zh() ? cn : en;
    const pct = x => Number((x*100).toFixed(1))+'%';
    const multiplierSymbol = '<var>ψ<sub>K</sub></var>';
    const requestedCountSymbol = '<var>K</var><sub>req</sub>';
    const batchMeanSymbol = '<var>L<sub>B</sub></var>';
    const steps = ['path','path','path','path','path','mean','batch','query','connect','query','connect'];
    const movieAnchors = [91,95,97];
    const durations = [2100,1800,1800,1800,2100,2600,3200,2300,2400,2300,2700];
    const startMs = durations.map((_,i)=>durations.slice(0,i).reduce((a,b)=>a+b,0));
    const totalMs = durations.reduce((a,b)=>a+b,0);
    const motion = matchMedia('(prefers-reduced-motion: reduce)');
    const st = {step:0, tab:2, mode:'teach', running:false, movieFrame:91, elapsed:0,
      wants:!motion.matches, visible:false, raf:0, lastTime:null};
    const sweep = {branch:'K',field:null,selected:null,running:false,wants:!motion.matches,
      visible:false,elapsed:0,raf:0,lastTime:null,done:false,drawTime:0};
    const sweepLength = 10500;
    const clamp = (v,min,max)=>Math.max(min,Math.min(max,v));
    const ease = x=>x*x*(3-2*x);
    const sweepObs = ()=>sweep.branch==='B'?batch:queries[0];
    const qIndex = () => st.step >= 9 ? 1 : 0;
    const branch = () => st.step < 7 ? 'B' : 'K';
    
    const groups = () => [t('Read the path','观察路径'),t('Add a batch','加入一批样本'),t('Query by the wall','墙边查询'),t('Query in open space','开阔处查询')];
    const phase = () => st.step<5?0:st.step<7?1:st.step<9?2:3;
    const tri = () => [t('Low','低'),t('Medium','中'),t('High','高')];
    const absolute = filename => new URL(filename,asset).href;
    const point = ([x,y]) => (10+340*x).toFixed(2)+','+(350-340*y).toFixed(2);
    const cx=x=>10+340*x, cy=y=>350-340*y;
    const cssNames = ['#4359ed','#b8552d','#615471'];
    function el(tag,attrs,parent,text) {
      const node=document.createElementNS(ns,tag);
      for(const [key,val] of Object.entries(attrs))node.setAttribute(key,val);
      if(text!==undefined)node.textContent=text;
      parent.append(node);return node;
    }
    const playbackIcon=`<svg class="fm-playback-icon" viewBox="0 0 20 20" aria-hidden="true" focusable="false"><path class="fm-icon-play" d="M4 2.5 17 10 4 17.5Z" fill="currentColor"/><g class="fm-icon-pause" fill="currentColor"><rect x="4" y="3" width="4.5" height="14" rx=".8"/><rect x="11.5" y="3" width="4.5" height="14" rx=".8"/></g><g class="fm-icon-replay" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M3.4 9a6.8 6.8 0 1 1 1.1 4.8"/><path d="M2.8 4.1v5.3h5.3"/></g></svg><span class="fm-btnlabel"></span>`;
    function updatePlaybackButton(button,state,label) {
      if(button.dataset.icon===state&&button.lastElementChild.textContent===label)return;
      button.dataset.icon=state;button.lastElementChild.textContent=label;
    }
    function markup() {
      root.innerHTML=`<div class="fm-wrap">
       <header class="fm-intro"><div class="fm-eyebrow">${t('Method','方法')}</div><h2>${t('Duo-Branch planning.','双分支规划。')}</h2>
       <p>${t('When the search needs samples, B sets a batch size. When a vertex requests neighbors, K scales the query. Follow both on the same search graph.','搜索需要补样时，B 决定新批次的大小；顶点查询近邻时，K 调整请求规模。在同一张搜索图上跟随两类决策。')}</p></header>
       <div class="fm-lab"><div class="fm-labhead"><h3>${t('Inside the planner','规划器如何运行')}</h3><div class="fm-segments" aria-label="${t('Replay source','回放来源')}"><button data-mode="teach">${t('Teaching scene','教学示例')}</button><button data-mode="movie">${t('Recorded run','实际录像')}</button></div></div>
       <div class="fm-workbench"><div class="fm-scene"><div class="fm-board"><svg class="fm-map" viewBox="0 0 360 360" role="img"></svg><video class="fm-video" muted playsinline preload="none" hidden></video></div>
       <div class="fm-legend"></div><div class="fm-transport"><button data-do="prev" aria-label="${t('Previous step or frame','上一步或上一帧')}">←</button><button data-do="play">${playbackIcon}</button><button data-do="next" aria-label="${t('Next step or frame','下一步或下一帧')}">→</button><input type="range" class="fm-seek" min="0" step="1" aria-label="${t('Replay position','回放位置')}"><span class="fm-time"></span></div></div>
       <div class="fm-info"><div id="neighbor-request" class="fm-observation"><div class="fm-eyebrow fm-eventtag"></div><h4 class="fm-eventtitle"></h4><p class="fm-eventtext"></p><div class="fm-live"></div><div class="fm-activity" aria-hidden="true"><i></i></div></div><div class="fm-flow" aria-label="${t('Decision flowchart','决策流程图')}"></div></div>
       <div class="fm-code"><div class="fm-codetop"><div class="fm-stack"><b data-alg="1">${t('Algorithm 1. Fuzzy Learning Informed Trees','算法 1　模糊学习知情树')}</b><b data-alg="2">${t('Algorithm 2. Observations for B-Net and K-Net','算法 2　B-Net 和 K-Net 的观测')}</b></div><div class="fm-segments" aria-label="${t('Pseudocode','伪代码')}"><button data-code="1">Alg. 1</button><button data-code="2">Alg. 2</button></div></div><div class="fm-stack">${[1,2].map(algorithmBody).join('')}</div></div></div></div>
       <div class="fm-fuzzy"><header class="fm-rulehead"><div><div class="fm-eyebrow">${t('Policy explorer','模糊策略')}</div><h3>${t('Open a fuzzy decision.','打开一次模糊决策。')}</h3><p>${t('Change the local invalid-sample fraction while the global statistics and the teaching scene stay fixed.','固定教学场景和全局统计，改变局部无效样本比例，观察规则权重与动作怎样变化。')}</p></div><div class="fm-segments"><button data-probe="B">${t('B · Batch','B · 批量')}</button><button data-probe="K">${t('K · Neighbors','K · 近邻')}</button></div></header>
       <div class="fm-policygrid"><div class="fm-policyinput"><h4>${t('Fuzzification','模糊化')}</h4><h5 class="fm-chartname">${t('Membership functions','隶属函数')}</h5>
       <svg class="fm-curves" viewBox="0 0 282 188" role="img"></svg><div class="fm-mus"></div><label for="fm-local">${t('Input','输入')} <var>L</var><span class="fm-local-readout"><svg aria-hidden="true" width="26" height="26" viewBox="0 0 26 26" fill="none" stroke-width="4"><circle cx="13" cy="13" r="11" stroke="#d6d9e0"/><circle class="fm-local-arc" cx="13" cy="13" r="11" pathLength="1" stroke="currentColor" stroke-dasharray="1" transform="rotate(-90 13 13)"/></svg><output class="fm-L"></output></span></label><input id="fm-local" type="range" min="0" max="10000" step="1"><div class="fm-fixed"></div><div class="fm-sweepcontrols"><button class="fm-sweepplay" data-do="sweep">${playbackIcon}</button><button class="fm-reset" data-do="reset">${t('Restore observation','恢复原观测')}</button></div></div>
       <div class="fm-policyrules"><h4>${t('TSK rule weights','TSK 规则权重')}</h4><p class="fm-hint"></p><div class="fm-matrix"></div><div class="fm-ruleinfo"></div></div>
       <div class="fm-policyout"><h4>${t('Defuzzification','解模糊化')}</h4><span class="fm-outputname"></span><strong class="fm-number"></strong><div class="fm-raw"></div><p class="fm-outtext"></p></div></div>
       </div></div>`;
    }
    let stageDrawing;
    function diagram() {
      const svg=$('.fm-map');svg.replaceChildren();
      stageDrawing={step:st.step,samples:[],edges:[],locals:[],lastCount:-1};
      const b=branch()==='B', qi=queries[qIndex()], kind=steps[st.step];
      svg.setAttribute('aria-label',t('Narrow Passage: five validated path states and sample validity around the active state.','窄通道中当前路径的五个状态与观察圈内的样本记录。'));
      const defs=el('defs',{},svg), pat=el('pattern',{id:'fm-grid-dots',width:14,height:14,patternUnits:'userSpaceOnUse'},defs);
      el('circle',{cx:2,cy:2,r:0.65,fill:'#cad0d8'},pat);
      el('rect',{x:10,y:10,width:340,height:340,fill:'url(#fm-grid-dots)'},svg);
      for(const [x,y,w,h] of scene.obstacles)el('rect',{x:cx(x),y:cy(y+h),width:340*w,height:340*h,fill:'#aeb6bf'},svg);
      const count=b&&kind!=='batch'?scene.initialCount:records.length;
      const locals=b?(kind==='path'?[path[st.step]]:path):[[qi.x,qi.y]],radius=b?batch.radius:qi.radius;
      if(kind==='connect')for(const [x,y] of qi.neighbors){
        const line=el('line',{x1:cx(qi.x),x2:cx(x),y1:cy(qi.y),y2:cy(y),stroke:'#7589a2','stroke-dasharray':'2.2 2','stroke-width':1},svg);
        stageDrawing.edges.push({line,x:cx(x),y:cy(y)});
      }
      for(const [i,p] of records.slice(0,count).entries()) {
        const sel=locals.some(([x,y])=>Math.hypot(x-p.x,y-p.y)<=radius);
        let mark;
        if(p.valid)mark=el('circle',{cx:cx(p.x),cy:cy(p.y),r:sel?2.35:1.65,fill:sel?'#284b73':'#8496a5'},svg);
        else {const x=cx(p.x),y=cy(p.y),r=sel?2.35:1.85;mark=el('path',{d:'M'+(x-r)+' '+(y-r)+'l'+2*r+' '+2*r+'m0 '+(-2*r)+'l'+(-2*r)+' '+2*r,stroke:'#b85127','stroke-width':1.55,fill:'none'},svg);}
        if(kind==='batch'&&i>=scene.initialCount)stageDrawing.samples.push({mark,valid:p.valid});
        if(sel&&(kind==='path'||kind==='query'))stageDrawing.locals.push({mark,valid:p.valid});
      }
      el('polyline',{points:path.map(point).join(' '),fill:'none',stroke:'#4359ed','stroke-width':2.55,'stroke-linejoin':'round'},svg);
      for(const [x,y] of locals)el('circle',{cx:cx(x),cy:cy(y),r:340*radius,fill:'none',stroke:b?'#4359ed':'#c45729','stroke-width':1.6},svg);
      const labelSize=16*360/(svg.getBoundingClientRect().width||360);
      for(const [i,[x,y]] of path.entries()){
        el('circle',{cx:cx(x),cy:cy(y),r:3.15,fill:'#fff',stroke:'#4359ed','stroke-width':1.75},svg);
        if(i===0||i===path.length-1)el('text',{x:cx(x),y:cy(y)+labelSize+4,'text-anchor':'middle',fill:'#172238','font-size':labelSize},svg,i===0?t('Start','起点'):t('Goal','终点'));
      }
      if(!b)el('circle',{cx:cx(qi.x),cy:cy(qi.y),r:4.9,stroke:'#b65129',fill:'white','stroke-width':2.5},svg);
      animateStage();
    }
    function animateStage(){
      if(!stageDrawing||st.mode!=='teach')return;
      const progress=st.preview?1:clamp((st.elapsed-startMs[st.step])/durations[st.step],0,1);
      const show=motion.matches?1:ease(clamp(progress/.85,0,1));
      const marks=stageDrawing.samples.length?stageDrawing.samples:stageDrawing.locals;
      const count=Math.ceil(marks.length*show);
      if(stageDrawing.lastCount!==count){
        for(const [i,{mark,valid}] of marks.entries()){
          if(stageDrawing.samples.length)mark.style.visibility=i<count?'visible':'hidden';
          else if(valid){mark.setAttribute('r',i<count?3.3:2.1);mark.setAttribute('fill',i<count?'#234f97':'#8190a4')}
          else mark.setAttribute('stroke-width',i<count?'2.6':'1.35');
        }
        stageDrawing.lastCount=count;
      }
      const qi=queries[qIndex()];
      for(const [i,{line,x,y}] of stageDrawing.edges.entries()){
        const head=clamp(show*(stageDrawing.edges.length+5)/5-i/5,0,1);
        line.setAttribute('x2',cx(qi.x)+(x-cx(qi.x))*head);line.setAttribute('y2',cy(qi.y)+(y-cy(qi.y))*head);
      }
      const svg=$('.fm-map');
      // Pan the viewport as a whole; observation circles always snap to real path/query states.
      const focus=i=>i<5?path[i]:i<7?[.5,.5]:i<9?[queries[0].x,queries[0].y]:[queries[1].x,queries[1].y];
      const prev=st.step?focus(st.step-1):[.5,.5], next=focus(st.step);
      const phase=motion.matches?1:ease(clamp(progress/.62,0,1));
      const framing=i=>steps[i]==='path'?326:steps[i]==='query'?313:steps[i]==='connect'?339:360;
      const previousSize=st.step?framing(st.step-1):360;
      const zoom=motion.matches?360:previousSize+(framing(st.step)-previousSize)*phase;
      const left=(360-zoom)*clamp(prev[0]+(next[0]-prev[0])*phase,0,1);
      const top=(360-zoom)*clamp(1-prev[1]-(next[1]-prev[1])*phase,0,1);
      svg.setAttribute('viewBox',[left.toFixed(2),top.toFixed(2),zoom,zoom].join(' '));
      $('.fm-activity i').style.transform='scaleX('+progress+')';
      $('.fm-seek').value=st.elapsed;
      const kind=steps[st.step];
      if(kind==='batch')showLive(marks.slice(0,count).filter(a=>a.valid).length+' / '+batch.count+t(' valid samples',' 个有效样本'));
      else if(kind==='mean'){
        const n=Math.min(path.length,1+Math.floor(show*path.length));
        showLive(n<path.length?batch.locals.slice(0,n).map(l=>pct(l.L)).join(' + ')+' …':batchMeanSymbol+' = '+pct(batch.L));
      }
    }
    function textTeach() {
      const kind=steps[st.step],q=queries[qIndex()];
      if(kind==='path'){
        const item=batch.locals[st.step];
        return [t('Measure the path','沿验证路径观察'),t('At path state ','路径状态 ')+(st.step+1),t('After the initial path is found, B measures the local invalid fraction around each state on the best validated path. Before the initial path, it observes the start.','有首解后，B 在当前最短已验证路径的每个状态附近统计无效比例。首解前则在起点附近观察。'),item.invalid+' / '+item.total+' = '+pct(item.L)];
      }
      if(kind==='mean')return [t('Batch observation','批次观测'),t('Average five neighborhoods','平均五个邻域'),t('Give every path state equal weight. This local mean joins the global invalid fraction G and a clipped proxy I for the informed-set volume.','路径上每个状态等权。局部均值、全局无效比例 G 和知情集体积的截断代理值 I 共同构成输入。'),batchMeanSymbol+' = '+pct(batch.L)];
      if(kind==='batch')return [t('Batch action','批次动作'),t('Add 125 valid samples','加入 125 个有效样本'),t('The fuzzy batch output is rounded. Rejected samples update the observation records without counting toward the valid batch.','对模糊输出取整。无效样本进入记录，只有有效样本计入所请求的批量。'),batch.raw.toFixed(2)+' → '+batch.count];
      if(kind==='query')return [t('Neighbor observation','近邻观测'),qIndex()?t('Query in open space','在开阔区域查询'):t('Query next to the wall','在墙边查询'),t('K uses only the neighborhood of the requesting vertex for its local input. The current batch still contains 125 valid samples.','K 的局部输入取自当前查询顶点的邻域。当前批量仍为 125 个有效样本。'),q.invalid+' / '+q.total+' = '+pct(q.L)];
      const readout = '<div class="fm-neighbor-readings">'+
        '<div><small>'+t('Policy multiplier','策略倍率')+'</small>'+multiplierSymbol+' = '+q.raw.toFixed(3)+'</div>'+
        '<div><small>'+t('Requested neighbors','请求近邻数')+'</small>'+requestedCountSymbol+' = '+q.count+'</div></div>';
      return [t('Neighbor action','近邻动作'),t('Request ','请求 ')+q.count+t(' candidates',' 个候选近邻'),t('FLIT* converts the multiplier into a neighbor count using graph size. Dashed links show the candidates before edge validation.','规划器结合图规模将倍率换算为请求数。虚线表示尚待边验证的候选近邻。'),readout];
    }
    function recorded() {
      const i=movieAnchors.indexOf(st.movieFrame);
      if(i<0)return [t('Planner footage','规划器实录'),t('Random Rectangles in 2D','二维随机矩形'),t('Scrub the full recorded run or jump to one of three annotated decisions. Playback time follows the video.','拖动进度查看完整录像，也可以定位三个带记录的决策帧。播放时间按录像计时。'),''];
      const descriptions=[
        [t('A new valid batch','一个新批次'),t('The batch changes from 74 to 104 valid samples. A neighbor request also changes at this recorded frame.','有效样本批量从 74 变为 104。同一记录帧也有近邻请求变化。'),'<var>B</var> 74 → 104'],
        [t('A query requests 56 neighbors','这一次请求 56 个近邻'),t('The batch remains 104. The local invalid-sample fraction around this query vertex is 38%.','批量仍为 104。这个查询顶点周围的无效样本比例为 38%。'),requestedCountSymbol+' 54 → 56'],
        [t('Another vertex requests 57','另一个顶点请求 57 个近邻'),t('The batch remains 104 and the local invalid-sample fraction is now 36%.','批量仍为 104，此查询的局部无效比例为 36%。'),requestedCountSymbol+' 55 → 57']
      ];
      return [t('Recorded decision','录像中的决策'),...descriptions[i]];
    }
    function algorithmLines(tab) {
      const query = '<var>x<sub>q</sub></var>';
      const local = '<var>l</var>(<var>x</var>)';
      if (tab === 1) return [
        [0,'<var>P</var> ← ∅, <var>c<sub>best</sub></var> ← ∞'],
        [0,t('Initialize with <var>B<sub>0</sub></var> valid samples','用 <var>B<sub>0</sub></var> 个有效样本初始化搜索')],
        [0,'<b>while</b> <var>t</var> &lt; <var>T<sub>τ</sub></var> <b>do</b>'],
        [1,'<var>e</var> ← <span class="fm-proc">NextSearchEvent</span>(<var>T<sub>τ</sub></var>)'],
        [1,'<b>if</b> <var>e</var> = Batch <b>then</b>'],
        [2,'<var>o<sup>B</sup></var> ← <span class="fm-proc">Observe</span>(<var>B</var>)'],
        [2,'<var>B</var> ← ⌊<var>π<sub>B</sub></var>(<var>o<sup>B</sup></var>) + ½⌋'],
        [2,t('Draw until <var>B</var> pass or time expires','采样至 <var>B</var> 个有效状态或超时')],
        [1,'<b>else if</b> <var>e</var> = Neighbor('+query+') <b>then</b>'],
        [2,'<var>o<sup>K</sup></var> ← <span class="fm-proc">Observe</span>(<var>K</var>, '+query+')'],
        [2,multiplierSymbol+' ← <var>π<sub>K</sub></var>(<var>o<sup>K</sup></var>)'],
        [2,t('Request '+requestedCountSymbol+' neighbors by Eq. (7)','按式（7）请求 '+requestedCountSymbol+' 个近邻')],
        [1,'<b>else if</b> <var>e</var> = ValidatedPath(<var>P′</var>) <b>and</b> <var>c</var>(<var>P′</var>) &lt; <var>c<sub>best</sub></var> <b>then</b>'],
        [2,'<var>P</var> ← <var>P′</var>, <var>c<sub>best</sub></var> ← <var>c</var>(<var>P′</var>)'],
        [1,'<b>else if</b> <var>e</var> = Stop <b>then</b>'],
        [2,'<b>return</b> <var>P</var>'],
        [0,'<b>return</b> <var>P</var>']
      ];
      return [
        [0,'<var>G</var> ← <var>ϕ</var>(<var>S<sup>+</sup></var>, <var>S<sup>−</sup></var>; 0)'],
        [0,'<b>if</b> <var>G</var> = 1 <b>then</b>'],
        [1,local+' ← <var>G</var>'],
        [0,'<b>else</b>'],
        [1,'<var>r</var> ← '+t('radius from Eq. (3)','由式（3）确定半径')],
        [1,local+' ← <var>ϕ</var>(<var>S<sub>r</sub><sup>+</sup></var>(<var>x</var>), <var>S<sub>r</sub><sup>−</sup></var>(<var>x</var>); <var>G</var>)'],
        [0,'<b>if</b> <var>h</var> = <var>K</var> <b>then</b>'],
        [1,'<var>L</var> ← <var>l</var>('+query+')'],
        [0,'<b>else if</b> <var>P</var> = ∅ <b>then</b>'],
        [1,'<var>L</var> ← <var>l</var>(<var>x<sub>s</sub></var>)'],
        [0,'<b>else</b>'],
        [1,'<var>L</var> ← <var>n<sub>P</sub></var><sup>−1</sup> ∑<sub><var>x</var>∈<var>P</var></sub> '+local],
        [0,'<var>I</var> ← 1 <b>if</b> <var>P</var> = ∅, <b>else</b> clip<sub>[0,1]</sub>(min{<var>V<sub>d</sub></var>(<var>c</var>(<var>P</var>)), <var>V<sub>X</sub></var>})'],
        [0,'<b>return</b> (<var>G</var>, <var>L</var>, <var>I</var>)']
      ];
    }
    function algorithmBody(tab) {
      const lines=algorithmLines(tab).map(([depth,line],j)=>
        `<div data-line="${j+1}" data-depth="${depth}"><span class="fm-lineno">${j+1}</span><code>${line}</code></div>`
      ).join('');
      return `<div class="fm-codebody" data-alg="${tab}">${lines}</div>`;
    }
    function code() {
      const teach=st.mode==='teach', i=teach?st.step:movieAnchors.indexOf(st.movieFrame), known=teach||i>=0;
      const b=teach?branch()==='B':i===0,sub=teach?steps[st.step]:'connect';
      let active;
      if (st.tab === 2) active = b ? [11,12] : [7,8];
      else if (b) active = sub === 'batch' || !teach ? [7,8] : [5,6];
      else active = sub === 'query' ? [9,10] : [11,12];
      for(const part of $$('[data-alg]')) part.setAttribute('aria-hidden',String(+part.dataset.alg!==st.tab));
      const body=$('.fm-codebody[data-alg="'+st.tab+'"]');
      for(const row of body.children)row.classList.toggle('fm-marked',known&&active.includes(Number(row.dataset.line)));
      $$('[data-code]').forEach(x=>x.setAttribute('aria-pressed',String(+x.dataset.code===st.tab)));
    }
    function buildFlow() {
      const teach=st.mode==='teach',labels=teach?groups():[t('Batch update','批量更新'),t('Neighbor query 1','近邻查询 1'),t('Neighbor query 2','近邻查询 2')];
      if(teach){
        $('.fm-flow').innerHTML=`<div class="fm-fork"><span>FLIT*</span><div class="fm-lanes">${[0,2].map((i)=>`<div class="fm-lane"><b>${i?'K':'B'}</b>${[i,i+1].map(j=>`<button data-jump="${j}">${labels[j]}</button>`).join('<i aria-hidden="true">›</i>')}</div>`).join('')}</div></div>`;
      }else $('.fm-flow').innerHTML=labels.map((s,j)=>'<button data-jump="'+j+'">'+s+'</button>').join('');
    }
    function showLive(html) {
      const out=$('.fm-live');
      if(out.dataset.value===html)return;
      out.dataset.value=html;
      out.innerHTML=html;
    }
    function displayEvent() {
      const teach=st.mode==='teach', d=teach?textTeach():recorded();
      $('.fm-eventtag').textContent=d[0];$('.fm-eventtitle').textContent=d[1];$('.fm-eventtext').textContent=d[2];showLive(d[3]);
      $$('.fm-flow [data-jump]').forEach(x=>x.setAttribute('aria-pressed',String(+x.dataset.jump===(teach?phase():movieAnchors.indexOf(st.movieFrame)))));
      const seek=$('.fm-seek');seek.max=teach?totalMs:299;seek.step=teach?10:1;seek.value=teach?st.elapsed:st.movieFrame;
      const idx=teach?st.step:st.movieFrame, end=teach?steps.length-1:299;
      $('.fm-time').textContent=teach?(idx+1)+' / '+(end+1):idx+' / '+end;
      $('[data-do="prev"]').disabled=idx===0;$('[data-do="next"]').disabled=idx===end;
      const finished=teach?st.elapsed>=totalMs:idx===end;
      updatePlaybackButton($('[data-do="play"]'),st.running?'pause':finished?'replay':'play',st.running?t('Pause','暂停'):finished?t('Replay','重播'):t('Play','播放'));
      $('.fm-activity').hidden=!teach;
      seek.setAttribute('aria-valuetext',teach?(idx+1)+' / '+steps.length:d[1]);
      code();
      if(teach&&stageDrawing?.step===st.step)animateStage();
    }
    function displayMode(){
      const teach=st.mode==='teach';
      $('.fm-map').hidden=!teach;$('.fm-map').style.display=teach?'block':'none';$('.fm-video').hidden=teach;
      $$('[data-mode]').forEach(x=>x.setAttribute('aria-pressed',String(x.dataset.mode===st.mode)));
      $('.fm-legend').innerHTML=teach?`<span>● ${t('Valid','有效')}</span><span>× ${t('Invalid','无效')}</span><span>━ ${t('Best path','当前路径')}</span><small>${t('Narrow Passage · teaching scene','窄通道 · 教学示例')}</small>`:`<small>${t('Original planner footage · Random Rectangles · 30 fps','规划器原始录像 · 随机矩形 · 30 帧/秒')}</small>`;
      buildFlow();if(teach)diagram();displayEvent();
    }
    function compute(){
      const o=sweepObs(),m=policy[sweep.branch],L=sweep.field??o.L,inputs=[o.G,L,o.I];
      const factors=inputs.map((x,i)=>{
        const logs=m.centers[i].map((c,j)=>-.5*((x-c)/m.widths[i][j])**2);
        const max=Math.max(...logs), scaled=logs.map(z=>Math.exp(z-max)),sum=scaled.reduce((s,z)=>s+z,0);
        return scaled.map(z=>z/sum);
      });
      const weights=m.consequents.map((_,i)=>factors[0][Math.floor(i/9)]*factors[1][Math.floor(i/3)%3]*factors[2][i%3]);
      const raw=weights.reduce((sum,w,i)=>sum+w*m.consequents[i],0);
      const mult=policy.eta*Math.E*1.5*Math.log(Math.max(2,o.n??2));
      return {o,m,L,weights,raw,mult,count:sweep.branch==='B'?Math.floor(raw+.5):Math.min(o.available,Math.ceil(raw*mult))};
    }
    let curveCache;
    function curves(v){
      const svg=$('.fm-curves');
      const width=Math.max(180,Math.round(svg.getBoundingClientRect().width));
      const x=s=>58+(width-83)*s,y=s=>131-114*s;
      const mu=(j,s)=>Math.exp(-.5*((s-v.m.centers[1][j])/v.m.widths[1][j])**2);
      if(!curveCache||curveCache.svg!==svg||curveCache.width!==width||curveCache.model!==v.m){
        svg.replaceChildren();svg.setAttribute('viewBox','0 0 '+width+' 188');
        svg.setAttribute('aria-label',t('Membership functions. Horizontal axis: local invalid-sample fraction L, from 0% to 100%. Vertical axis: membership degree, from 0 to 1.','隶属函数。横轴为局部无效样本比例 L，范围 0% 至 100%。纵轴为隶属度，范围 0 至 1。'));
        el('text',{x:-76,y:18,transform:'rotate(-90)','text-anchor':'middle',class:'fm-axis-title'},svg,t('Membership degree','隶属度'));
        const xLabel=el('text',{x:(x(0)+x(1))/2,y:179,'text-anchor':'middle',class:'fm-axis-title'},svg,t('Local invalid fraction ','局部无效比例 '));
        el('tspan',{'font-style':'italic'},xLabel,'L');
        [0,.5,1].forEach(n=>{el('line',{x1:x(0),x2:x(1),y1:y(n),y2:y(n),stroke:'#dadcd9','stroke-width':1},svg);
          el('text',{x:x(0)-8,y:y(n)+5,'text-anchor':'end','font-size':16,fill:'#39445a'},svg,String(n));
          el('text',{x:x(n),y:153,'text-anchor':'middle','font-size':16,fill:'#39445a'},svg,pct(n))});
        for(let j=0;j<3;j++)el('polyline',{points:Array.from({length:181},(_,i)=>x(i/180)+','+y(mu(j,i/180))).join(' '),fill:'none',stroke:cssNames[j],'stroke-width':2,'stroke-dasharray':['none','6 3','2 2'][j]},svg);
        const cursor=el('line',{y1:y(1),y2:y(0),stroke:'#263149','stroke-width':1.1},svg);
        const dots=cssNames.map(c=>el('circle',{r:3.6,fill:c,stroke:'#fff','stroke-width':1},svg));
        curveCache={svg,width,model:v.m,cursor,dots};
      }
      const pos=x(v.L);curveCache.cursor.setAttribute('x1',pos);curveCache.cursor.setAttribute('x2',pos);
      const values=cssNames.map((_,j)=>mu(j,v.L));
      values.forEach((m,j)=>{curveCache.dots[j].setAttribute('cx',pos);curveCache.dots[j].setAttribute('cy',y(m))});
      $('.fm-mus').innerHTML=tri().map((l,i)=>'<span><i style="background:'+cssNames[i]+'"></i>'+l+' '+values[i].toFixed(2)+'</span>').join('');
    }
    function policyUI() {
      const v=compute(),b=sweep.branch==='B',names=tri(),isTrial=sweep.field!==null;
      const best=v.weights.indexOf(Math.max(...v.weights)),id=sweep.selected??best,weight=v.weights[id],z=v.m.consequents[id];
      $$('[data-probe]').forEach(x=>x.setAttribute('aria-pressed',String(x.dataset.probe===sweep.branch)));
      updatePlaybackButton($('.fm-sweepplay'),sweep.running?'pause':sweep.done?'replay':'play',sweep.running?t('Pause sweep','暂停扫描'):sweep.done?t('Replay sweep','重播扫描'):t('Play sweep','播放扫描'));
      $('.fm-L').textContent = (v.L * 100).toFixed(1) + '%';
      $('.fm-local-arc').setAttribute('stroke-dashoffset', 1 - v.L);
      $('#fm-local').value = Math.round(v.L * 10000);
      $('#fm-local').setAttribute('aria-valuetext',pct(v.L));$('.fm-reset').disabled=!isTrial;
      $('.fm-fixed').innerHTML='<span><var>G</var> = '+pct(v.o.G)+'</span><span><var>I</var> = '+v.o.I.toFixed(3)+'</span>'+(b?'':'<span><var>n</var> = '+v.o.n+'</span>');curves(v);
      $('.fm-hint').textContent=t('Each square is one rule. Rows vary L; columns vary I. Color intensity shows its weight.','每格一条规则。行对应局部 L，列对应知情集 I。色深表示权重。');
      const matrix=$('.fm-matrix');
      if(matrix.dataset.lang!==String(zh())){
        matrix.dataset.lang=String(zh());matrix.innerHTML=names.map((name,g)=>`<div><strong><var>G</var> · ${name}</strong><div class="fm-squares">${Array.from({length:9},(_,j)=>`<button data-rule="${g*9+j}">${g*9+j+1}</button>`).join('')}</div></div>`).join('');
      }
      $$('[data-rule]').forEach((button,i)=>{
        const w=v.weights[i];
        button.style.setProperty('--w',(.045+.8*Math.sqrt(w)).toFixed(4));
        button.dataset.bright=String(w>.3);button.setAttribute('aria-pressed',String(id===i));
        button.setAttribute('aria-label',t('Rule ','规则 ')+(i+1)+', '+names[Math.floor(i/9)]+', '+names[Math.floor(i/3)%3]+', '+names[i%3]+', '+pct(w));
      });
      $('.fm-ruleinfo').innerHTML='<span><b>'+t('Rule ','规则 ')+(id+1)+'</b> · '+names[Math.floor(id/9)]+' / '+names[Math.floor(id/3)%3]+' / '+names[id%3]+'</span><span class="fm-contribution">'+pct(weight)+' × '+z.toFixed(2)+' = '+(weight*z).toFixed(3)+'</span>';
      $('.fm-outputname').innerHTML=(isTrial?t('Trial output · ','试算 · '):'')+(b?t('Valid samples','有效样本'):t('Requested neighbors','请求近邻数')+' '+requestedCountSymbol);
      $('.fm-number').textContent=v.count;
      $('.fm-raw').innerHTML=b?'round('+v.raw.toFixed(2)+')':multiplierSymbol+' = '+v.raw.toFixed(3)+'<br>⌈'+v.raw.toFixed(3)+' × '+v.mult.toFixed(2)+'⌉';
      $('.fm-outtext').textContent=b?t('The weighted sum is rounded to the next batch size.','对全部规则的加权和取整得到批量。'):t('The weighted sum gives a multiplier. Graph size converts it to a count, capped by the available vertices.','规则加权和给出倍率，结合图规模并受可用顶点数限制，得到请求数。');
    }
    function suspendLab(){
      st.running=false;st.lastTime=null;cancelAnimationFrame(st.raf);
      const v=$('.fm-video');if(v&&!v.paused)v.pause();
    }
    function stop(){st.wants=false;suspendLab()}
    function setTime(ms,preview=false){
      const before=st.step;
      st.elapsed=clamp(ms,0,totalMs);st.preview=preview;
      st.step=startMs.findLastIndex(t=>t<=st.elapsed);
      if(st.step!==before||preview){
        st.tab=['path','mean','query'].includes(steps[st.step])?2:1;
        displayEvent();diagram();
      }else animateStage();
    }
    function move(step){
      stop();setTime(startMs[clamp(step,0,steps.length-1)],true);
    }
    function labFrame(now){
      if(!st.running||st.mode!=='teach')return;
      const dt=st.lastTime===null?0:now-st.lastTime;st.lastTime=now;
      setTime(st.elapsed+dt);
      if(st.elapsed>=totalMs){stop();displayEvent();animateStage();return}
      st.raf=requestAnimationFrame(labFrame);
    }
    function loadVideo(){
      const video=$('.fm-video');
      if(!video.getAttribute('src')){
        video.preload='auto';video.src=absolute('rr-planning.mp4');video.load();
      }
      return video;
    }
    function seekMovie(frame) {
      stop();st.movieFrame=Math.max(0,Math.min(299,frame));st.tab=1;
      const video=loadVideo();if(video.readyState>=1)video.currentTime=(st.movieFrame+.1)/30;
      displayEvent();
    }
    function movieEvents(){
      const video=$('.fm-video');
      video.addEventListener('loadedmetadata',()=>{video.currentTime=(st.movieFrame+.1)/30});
      video.addEventListener('timeupdate',()=>{if(st.mode==='movie'&&st.running&&video.readyState>=2&&!video.seeking){st.movieFrame=Math.min(299,Math.floor(video.currentTime*30+.001));displayEvent()}});
      video.addEventListener('ended',()=>{if(st.mode==='movie'){st.movieFrame=299;stop();displayEvent()}});
      video.addEventListener('error',()=>{if(st.mode==='movie'){stop();displayEvent();$('.fm-eventtext').textContent=t('The recording could not load. The teaching scene remains available.','录像未能加载，可切换到教学示例。')}});
    }
    function syncLab(){
      const shouldRun=st.wants&&st.visible&&!document.hidden;
      if(shouldRun===st.running)return;
      if(!shouldRun)suspendLab();
      else {
        st.running=true;st.preview=false;
        if(st.mode==='movie'){
          const video=loadVideo();video.play().catch(()=>{if(st.running&&st.mode==='movie'){stop();displayEvent()}});
        }else {st.lastTime=null;st.raf=requestAnimationFrame(labFrame)}
      }
      displayEvent();
    }
    function play(){
      if(st.running){stop();displayEvent();return}
      if(st.mode==='teach'&&st.elapsed>=totalMs)setTime(0);
      if(st.mode==='movie'&&st.movieFrame>=299)loadVideo().currentTime=0;
      st.wants=true;syncLab();
    }
    function suspendSweep(){sweep.running=false;sweep.lastTime=null;cancelAnimationFrame(sweep.raf)}
    function stopSweep(){sweep.wants=false;suspendSweep()}
    function resetSweep(){
      stopSweep();sweep.elapsed=0;sweep.done=false;sweep.selected=null;sweep.field=null;sweep.origin=null;
    }
    function sweepFrame(now){
      if(!sweep.running)return;
      const dt=sweep.lastTime===null?0:now-sweep.lastTime;sweep.lastTime=now;
      sweep.elapsed=Math.min(sweepLength,sweep.elapsed+dt);
      if(now-sweep.drawTime>1000/32||sweep.elapsed===sweepLength){
        sweep.drawTime=now;
        const origin=sweep.origin??sweepObs().L;
        const stops=sweep.branch==='B'?[origin,0,.20,.245,.285,.38,1]:[origin,0,.20,.40,.65,1];
        const scan=sweep.elapsed/sweepLength*(stops.length-1),i=Math.min(Math.floor(scan),stops.length-2);
        sweep.field=stops[i]+(stops[i+1]-stops[i])*ease(scan-i);
        if(sweep.elapsed===sweepLength){stopSweep();sweep.done=true}
        policyUI();
      }
      if(sweep.running)sweep.raf=requestAnimationFrame(sweepFrame);
    }
    function syncSweep(){
      const shouldRun=sweep.wants&&sweep.visible&&!document.hidden;
      if(shouldRun===sweep.running)return;
      if(!shouldRun)suspendSweep();
      else{sweep.running=true;sweep.lastTime=null;sweep.raf=requestAnimationFrame(sweepFrame)}
      policyUI();
    }
    function toggleSweep(){
      if(sweep.running){stopSweep();policyUI();return}
      if(sweep.done){resetSweep()}
      if(sweep.elapsed===0)sweep.origin=sweep.field??sweepObs().L;
      sweep.wants=true;syncSweep();
    }
    function setMode(mode){
      stop();st.mode=mode;
      if(mode==='movie'){st.tab=1;loadVideo()}else st.tab=['path','query','mean'].includes(steps[st.step])?2:1;
      displayMode();
    }
    function bind() {
      root.onclick=event=>{
        const btn=event.target.closest('button');if(!btn||!root.contains(btn))return;
        const d=btn.dataset;
        if(d.mode){setMode(d.mode);return}
        if(d.code){st.tab=+d.code;code();return}
        if(d.probe){resetSweep();sweep.branch=d.probe;policyUI();return}
        if(d.jump!==undefined){if(st.mode==='movie')seekMovie(movieAnchors[+d.jump]);else move([0,5,7,9][+d.jump]);return}
        if(d.rule!==undefined){stopSweep();sweep.selected=+d.rule;policyUI();return}
        if(d.do==='play'){play();return}
        if(d.do==='sweep'){toggleSweep();return}
        if(d.do==='reset'){resetSweep();policyUI();return}
        if(d.do==='prev'||d.do==='next'){const offset=d.do==='prev'?-1:1;if(st.mode==='movie')seekMovie(st.movieFrame+offset);else move(st.step+offset)}
      };
      $('.fm-seek').oninput=e=>{if(st.mode==='movie')seekMovie(+e.target.value);else{stop();setTime(+e.target.value);displayEvent();animateStage()}};
      $('#fm-local').oninput=e=>{resetSweep();sweep.field=+e.target.value/10000;policyUI()};
      movieEvents();
    }
    let plotSizeObserver,visibility;
    function render(){
      plotSizeObserver?.disconnect();visibility?.disconnect();st.visible=false;sweep.visible=false;
      markup();bind();displayMode();policyUI();if(st.mode==='movie')loadVideo();
      plotSizeObserver=new ResizeObserver(()=>{
        curves(compute());
        if(st.mode==='teach')diagram();
      });
      plotSizeObserver.observe($('.fm-curves'));plotSizeObserver.observe($('.fm-board'));
      visibility=new IntersectionObserver(entries=>{
        for(const entry of entries){
          if(entry.target===$('.fm-board')){st.visible=entry.isIntersecting;syncLab()}
          if(entry.target===$('.fm-policygrid')){sweep.visible=entry.isIntersecting;syncSweep()}
        }
      },{threshold:0});
      visibility.observe($('.fm-board'));visibility.observe($('.fm-policygrid'));
    }
    window.addEventListener('flit-language',()=>{suspendLab();suspendSweep();render()});
    document.addEventListener('visibilitychange',()=>{syncLab();syncSweep()});
    motion.addEventListener('change',()=>{if(motion.matches){stop();stopSweep();displayEvent();policyUI()}});
    render();
    function openNeighborRequest(){
      if(location.hash!=='#neighbor-request')return;
      if(st.mode!=='teach')setMode('teach');
      move(steps.lastIndexOf('connect'));
      $('.fm-observation').scrollIntoView({block:'center',behavior:'instant'});
    }
    window.addEventListener('hashchange',openNeighborRequest);
    openNeighborRequest();
  }
  if(window.FLIT_METHOD_DATA)start();else{
    const data=document.createElement('script');data.src=new URL('teaching-data.js',asset);data.onload=start;document.head.append(data);
  }
})();
