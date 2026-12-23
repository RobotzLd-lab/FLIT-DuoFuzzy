(() => {
  const root = document.getElementById('flit-path-credit');
  const $ = selector => root.querySelector(selector);
  const words = {
    en: {learning:'Duo-branch learning',title:'Learning from path improvements',episode:'Planning episode',system:'Duo-branch training loop',initial:'Initial path',shorter:'Shorter path',start:'Start',goal:'Goal',validated:'Validated path',previous:'Previous path',clock:'Decision timeline',ms:'Time (ms)',batch:'Batch size',neighbors:'Neighbor query',before:'ms earlier',replay:'Replay buffer',critic:'Critic',actor:'Fuzzy actor',after:'After the episode',map:'Illustrative planning scene',event:'Path event'},
    zh: {learning:'双分支学习',title:'一次路径改进，怎样训练两个分支？',episode:'规划过程',system:'双分支训练循环',initial:'初始路径',shorter:'更短路径',start:'起点',goal:'终点',validated:'当前已验证路径',previous:'上一条路径',clock:'决策时间线',ms:'时间（毫秒）',batch:'批量大小',neighbors:'近邻查询',before:'毫秒前',replay:'经验回放池',critic:'评价网络',actor:'模糊策略',after:'回合结束后',map:'规划示意场景',event:'路径事件'}
  };
  Object.assign(words.en,{tree:'Search trees',batchSamples:'Batch samples',scrub:'Click or drag ↔',contribution:'Event contribution',discount:'Time discount',searching:'Searching for the initial path',});
  Object.assign(words.zh,{tree:'搜索树',batchSamples:'本批样本',scrub:'点击或拖动 ↔',contribution:'本次事件贡献',discount:'时间折扣系数',searching:'正在寻找初始路径',});
  const times = {initial:80,shorter:200};
  const starts = {B:[0,160],K:[0,64,112,220]};
  const paths = {
    initial:'24,137 60,124 74,47 117,27 194,19 251,49 309,38',
    shorter:'24,137 76,138 136,141 200,137 234,122 268,77 309,38'
  };
  const horizon=240, halfLife=80;
  const subscripts='₁₂₃₄';
  Object.assign(words.en,{ruleCaption:'27 TSK rules',membership:'Local membership functions',sourceFigure:'FLIT* · Figure 1',close:'Close',inspect:'Enlarge the original actor figures',pathNeighborhoods:'Path neighborhoods',queryNeighborhood:'Query neighborhood'});
  Object.assign(words.zh,{ruleCaption:'27 条 TSK 规则',membership:'局部输入的隶属函数',sourceFigure:'FLIT* · 论文图 1',close:'关闭',inspect:'放大模糊策略原图',pathNeighborhoods:'沿路径的各个邻域',queryNeighborhood:'当前查询顶点的邻域'});
  const motionPreference=matchMedia('(prefers-reduced-motion: reduce)');
  const state={time:motionPreference.matches?times.initial:0,lang:'en',playing:!motionPreference.matches,phase:0};
  Object.assign(words.en,{
    pause:'Pause',play:'Play loop',multiplier:'Neighbor multiplier',selection:'Selected interval',
    stages:['Sample replay','Fit critic','Evaluate actor','Update actor'],
    notes:['Each branch draws a minibatch from its own replay buffer.','Each critic fits its return target. B uses one interval and K uses up to eight.',
      'The fuzzy actor proposes an action. Its critic evaluates that action.','With the critic fixed, its action gradient updates Gaussian centers, widths and the 27 rule outputs.'],
    targetB:'1-interval target',targetK:'Up to 8 intervals',params:'27 rule outputs',samples:'Replay · batch of 64',loopLabel:'DDPG update stages',excerpt:'Selected planning interval',
  });
  Object.assign(words.zh,{
    pause:'暂停',play:'播放循环',multiplier:'近邻倍率',selection:'所选决策区间',
    stages:['回放采样','拟合 Critic','评估动作','更新 Actor'],
    notes:['两个分支分别从自己的经验池抽取一批样本。','各自的 Critic 拟合回报目标。B 的目标跨 1 个决策区间，K 最多跨 8 个。',
      '模糊 Actor 提出动作，由同一分支的 Critic 给这个动作估值。','固定 Critic，用它对动作的梯度更新高斯中心、宽度和 27 条规则的后件。'],
    targetB:'单区间目标',targetK:'最多 8 个区间',params:'27 个规则后件',samples:'回放采样 · 每批 64 条',loopLabel:'DDPG 更新步骤',excerpt:'所选规划区间',
  });
  function actionAt(branch,t) {
    const i=starts[branch].findLastIndex(s=>s<=t);
    const delay=t-starts[branch][i];
    return {i,label:branch+subscripts[i],delay,factor:2**(-delay/halfLife)};
  }
  // A fixed illustrative trace makes the same scrub position reversible.
  const trees = [
    [[0,-1,24,137],[6,0,42,123],[14,1,54,96],[25,2,76,87],[34,2,62,71],[47,4,77,59],[57,1,69,132],[73,5,83,40],[90,6,95,137],[110,8,125,148],[136,9,151,136],[157,10,176,142],[182,11,196,125],[214,12,213,118],[234,13,231,109]],
    [[0,-1,309,38],[10,0,286,46],[20,1,265,39],[31,1,277,63],[42,2,249,34],[55,3,256,77],[68,4,234,30],[78,6,218,39],[102,5,238,90],[123,8,227,102],[148,9,217,116],[171,3,295,79],[194,10,203,126],[217,12,191,139],[237,11,314,72]]
  ];
  const searchSteps = [];
  trees.forEach(nodes => nodes.forEach(([at,parent,x,y])=>{
    if(parent < 0) return;
    const element=document.createElementNS('http://www.w3.org/2000/svg','g');
    const [, ,px,py]=nodes[parent];
    element.innerHTML='<line x1="'+px+'" y1="'+py+'" x2="'+x+'" y2="'+y+'"/><circle cx="'+x+'" cy="'+y+'" r="1.6"/>';
    $('.pc-search-tree').append(element);
    searchSteps.push({at,element});
  }));
  // Use the illustrative trace itself for both overlays. Dots represent
  // samples in this batch, not a measured planner batch size.
  const samples=trees.flat().filter(([,parent])=>parent>=0);
  const queries=[trees[0][0],trees[0][4],trees[1][8],trees[0][13]];
  function drawActions(t){
    const batch=actionAt('B',t),query=actionAt('K',t);
    const dots=$('.pc-batch-dots'),region=$('.pc-query');
    if(dots.dataset.batch!==batch.label){
      dots.dataset.batch=batch.label;
      dots.innerHTML=samples.filter(([at])=>actionAt('B',at).i===batch.i)
        .map(([, ,x,y])=>`<circle cx="${x}" cy="${y}" r="2.9"/>`).join('');
      setText($('.pc-batch-key b'),batch.label);
    }
    if(region.dataset.interval===query.label)return;
    region.dataset.interval=query.label;
    const queryBatch=actionAt('B',starts.K[query.i]).i;
    const [dx,dy]=[[-9,-26],[-22,-37],[-22,-18],[-23,-22]][query.i];
    setText($('.pc-query-key b'),query.label);
    const [, ,x,y]=queries[query.i];
    const neighbors=samples.filter(([at])=>at<(starts.B[queryBatch+1]??horizon))
      .map(([, ,px,py])=>({px,py,d:Math.hypot(px-x,py-y)}))
      .filter(p=>p.d>0&&p.d<=45).sort((a,b)=>a.d-b.d).slice(0,4);
    const radius=Math.max(19,...neighbors.map(p=>p.d+3));
    region.innerHTML=`<circle cx="${x}" cy="${y}" r="${radius}" fill="currentColor" fill-opacity=".08" stroke-dasharray="3 2"/>
      ${neighbors.map(({px,py})=>`<line x1="${x}" y1="${y}" x2="${px}" y2="${py}" stroke-dasharray="2 2"/>`).join('')}
      <circle cx="${x}" cy="${y}" r="6.5" fill="white"/><circle cx="${x}" cy="${y}" r="3.1" fill="currentColor"/>
      <g transform="translate(${x+dx} ${y+dy})"><rect x="-11" y="-8" width="22" height="16" rx="4" fill="currentColor"/><text y="4">${query.label}</text></g>`;
  }
  const rails={};
  for(const branch of ['B','K']) {
    const intervals=starts[branch];
    const rail=$('[data-rail='+branch+']');
    rails[branch]=intervals.map((start,i)=>{
      const el=document.createElement('span');
      const duration=(intervals[i+1]??horizon)-start;
      el.style.width=100*duration/horizon+'%';
      const label=document.createElement('b');
      label.textContent=branch+subscripts[i];
      el.append(label);
      rail.append(el);
      return {el,duration};
    });
  }
  const slider=$('.pc-scrub');
  const setText=(el,value)=>{if(el.textContent!==value) el.textContent=value};
  const lab=$('.pc-lab');
  const loopArt=[];
  const phaseLength=[1650,1950,1950,2200];
  let phaseClock=0, frame=0, previousFrame=0, visible=true;
  function showOriginals(branch) {
    const c=words[state.lang], prefix='assets/training/'+branch.toLowerCase();
    setText($('#pc-inspect-title'),branch+'-Net · '+c.actor);
    $('.pc-inspect-mf').src=prefix+'-membership.webp';
    $('.pc-inspect-mf').alt=branch+' · '+c.membership;
    $('.pc-inspect-rules').src=prefix+'-rules.webp';
    $('.pc-inspect-rules').alt=branch+' · '+c.ruleCaption;
    $('.pc-inspect').showModal();
  }
  function buildCircuit(branch) {
    const host=$('[data-loop='+branch+']');
    const color=branch==='B'?'#4c61a8':'#a04f31';
    const tip='pc-tip-'+branch;
    const prefix='assets/training/'+branch.toLowerCase();
    const wire=(name,path)=>'<path class="wire '+name+'" d="'+path+'" marker-end="url(#'+tip+')"/>';
    // The neighborhood observation, critic and fuzzy actor all use the corresponding branch of Fig. 1.
    host.innerHTML='<div class="pc-lane-head"><div><b class="pc-lane-name">'+branch+'-Net</b><span class="pc-lane-purpose"><span class="pc-purpose-label"></span>'+(branch==='K'?' ψ<sub>K</sub>':'')+'</span></div><span class="pc-lane-record"></span></div>'+
      '<div class="pc-figure-strip"><svg class="pc-circuit" viewBox="0 0 432 86" aria-hidden="true"><defs><marker id="'+tip+'" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="4" markerHeight="4" orient="auto"><path d="M0 0 8 4 0 8Z" fill="'+color+'"/></marker></defs>'+
      wire('replay-wire','M119 43 H143')+
      wire('policy-wire','M319 14 C297 1 250 1 230 13')+
      wire('return','M230 73 C253 85 294 85 319 71')+
      '<text x="259" y="25" text-anchor="middle">π(o)</text><text x="259" y="69" text-anchor="middle">∇ₐQ</text>'+
      '<image x="1" y="8" width="114" height="70" data-src="'+prefix+'-neighborhood.webp"/>'+
      '<image x="148" y="13" width="95" height="60" data-src="'+prefix+'-critic.svg"/>'+
      '<g data-inspect="'+branch+'"><rect x="273" y="16" width="158" height="55" fill="transparent"/><image x="273" y="18" width="58" height="50" data-src="'+prefix+'-membership.webp"/>'+
      '<image x="336" y="18" width="95" height="50" data-src="'+prefix+'-rules.webp"/></g>'+
      '<circle class="packet" r="3.5"/></svg></div>'+
      '<div class="pc-node-labels"><div><b class="replay-name"></b><small class="replay-meta"></small></div><div><b>Critic Q<sub>'+branch+'</sub></b><small class="critic-meta"></small></div><div><button class="pc-actor-zoom" type="button" data-inspect="'+branch+'"><span class="actor-name"></span> π<sub>'+branch+'</sub> ↗</button><small class="actor-meta"></small></div></div>';
    const paths=['.replay-wire',null,'.policy-wire','.return'].map(sel=>{
      if(!sel)return null;
      const el=host.querySelector(sel);return {el,length:el.getTotalLength()};
    });
    return {host,paths,dot:host.querySelector('.packet')};
  }
  for(const b of ['B','K'])loopArt.push(buildCircuit(b));
  function loadCircuitImages(){
    for(const img of document.querySelectorAll('.pc-circuit image[data-src]')){
      img.setAttribute('href',img.dataset.src);
      img.removeAttribute('data-src');
    }
  }
  if('IntersectionObserver' in window){
    const near=new IntersectionObserver(entries=>{
      if(!entries.some(entry=>entry.isIntersecting))return;
      near.disconnect();
      loadCircuitImages();
    },{rootMargin:'350px 0px'});
    near.observe($('.pc-system'));
  }else loadCircuitImages();
  function paintLoop() {
    const i=state.phase, progress=Math.min(1,phaseClock/phaseLength[i]);
    for(const art of loopArt){
      const wire=art.paths[i];
      if(wire){
        const point=wire.el.getPointAtLength(wire.length*Math.min(1,progress*(i===3?1.65:1.15)));
        art.dot.setAttribute('cx',point.x);art.dot.setAttribute('cy',point.y);
      }
      art.dot.style.display=wire?'':'none';
    }
  }
  function labelPhase() {
    const c=words[state.lang];
    lab.dataset.stage=state.phase;
    lab.querySelectorAll('[data-phase]').forEach((b,i)=>{
      setText(b,c.stages[i]);b.setAttribute('aria-pressed',String(i===state.phase));
    });
    setText($('.pc-step-copy'),c.notes[state.phase]);
    setText($('.pc-run'),state.playing?'Ⅱ '+c.pause:'▶ '+c.play);
  }
  function tick(now) {
    const elapsed=previousFrame?now-previousFrame:0;
    previousFrame=now;
    phaseClock+=elapsed;
    while(phaseClock>=phaseLength[state.phase]){
      phaseClock-=phaseLength[state.phase];
      state.phase=(state.phase+1)%phaseLength.length;
      labelPhase();
    }
    paintLoop();frame=requestAnimationFrame(tick);
  }
  function syncLoop() {
    const running=state.playing&&visible&&!document.hidden;
    if(running&&!frame){previousFrame=0;frame=requestAnimationFrame(tick)}
    if(!running&&frame){cancelAnimationFrame(frame);frame=0;previousFrame=0}
  }
  const rewardSymbol={initial:'r₁',shorter:'r₂'};
  function lastEvent(t) {
    return t>=times.shorter?'shorter':t>=times.initial?'initial':null;
  }
  function drawEpisode(c,t,last) {
    drawActions(t);
    for(const step of searchSteps)step.element.style.display=step.at<=t?'':'none';
    $('.pc-route').setAttribute('points',last?paths[last]:'');
    $('.pc-old-route').setAttribute('points',paths.initial);
    $('.pc-old-route').setAttribute('visibility',last==='shorter'?'visible':'hidden');
    $('.pc-current-key').style.visibility=last?'visible':'hidden';
    $('.pc-previous-key').hidden=false;
    $('.pc-previous-key').style.visibility=last==='shorter'?'visible':'hidden';
    setText($('#pc-map-title'),c.map+' · '+(last?c[last]:c.searching)+' · '+actionAt('B',t).label+' '+c.batchSamples+' · '+actionAt('K',t).label+' '+c.neighbors);
    const pin=$('.pc-pin');
    pin.style.left=100*t/horizon+'%';
    const shift=Math.min(50,50*t/15)+Math.max(0,50-50*(horizon-t)/15);
    pin.style.setProperty('--badge-shift',-shift+'%');
    setText($('.pc-pin strong'),t+' ms');
    for(const branch of ['B','K']) {
      const action=actionAt(branch,t);
      rails[branch].forEach(({el,duration},i)=>{
        const active=i===action.i;
        const elapsed=active?100*action.delay/duration:0;
        el.classList.toggle('on',active);
        el.style.setProperty('--elapsed-width',elapsed+'%');
      });
    }
  }
  function renderTime(announce=false) {
    const c=words[state.lang], t=state.time;
    const last=lastEvent(t);
    const event=last&&times[last]===t?last:null;
    root.querySelectorAll('[data-event]').forEach(el=>el.setAttribute('aria-pressed',String(el.dataset.event===event)));
    slider.value=t;
    const label=t+' ms · '+(last?c[last]:c.searching)+' · '+actionAt('B',t).label+' / '+actionAt('K',t).label;
    slider.setAttribute('aria-valuetext',label);
    drawEpisode(c,t,last);
    setText($('.pc-receipt-title'),event?c[event]+' · '+c.contribution:c.excerpt+' · '+c.discount);
    for(const branch of ['B','K']){
      const action=actionAt(branch,t);
      const focus=action.label+' · '+action.factor.toFixed(2)+(event?rewardSymbol[event]:'×');
      setText($('.pc-receipt-'+branch.toLowerCase()),focus);
      const record=$('[data-loop='+branch+'] .pc-lane-record');
      setText(record,action.label+' · '+action.delay+' ms');
      record.setAttribute('aria-label',c.selection+' · '+action.label+' · '+action.delay+' '+c.before);
    }
    if(announce)setText($('.pc-live'),label+' · '+c.after);
  }
  function renderLanguage() {
    state.lang=document.documentElement.lang.startsWith('zh')?'zh':'en';
    const c=words[state.lang];
    root.lang=state.lang==='en'?'en':'zh-CN';
    root.querySelectorAll('[data-word]').forEach(el=>setText(el,c[el.dataset.word]));
    $('.pc-switch').setAttribute('aria-label',c.event);
    slider.setAttribute('aria-label',c.clock+' · '+c.ms);
    $('.pc-phases').setAttribute('aria-label',c.loopLabel);
    for(const {host} of loopArt){
      const b=host.dataset.loop;
      setText(host.querySelector('.pc-purpose-label'),b==='B'?c.batch:c.multiplier);
      setText(host.querySelector('.replay-name'),b==='B'?c.pathNeighborhoods:c.queryNeighborhood);
      setText(host.querySelector('.replay-meta'),c.samples);
      setText(host.querySelector('.critic-meta'),c['target'+b]);
      setText(host.querySelector('.actor-name'),c.actor);
      setText(host.querySelector('.actor-meta'),c.params);
      host.querySelector('.pc-actor-zoom').setAttribute('aria-label',b+'-Net · '+c.inspect);
    }
  }
  // The planning example and the DDPG animation have independent clocks.
  const episodeButton=$('.pc-episode-run');
  let autoplay=!motionPreference.matches,inView=!('IntersectionObserver' in window);
  let episodeFrame=0,previous=0,held=0,dragging=false;
  const msPerStep=40;
  function advanceEpisode(now){
    episodeFrame=0;
    if(!previous)previous=now;
    held+=Math.min(100,now-previous);
    previous=now;
    const hold=state.time===times.initial||state.time===times.shorter?1300:state.time===horizon?750:0;
    if(held>=msPerStep+hold){
      held-=msPerStep+hold;
      state.time=state.time===horizon?0:state.time+1;
      renderTime();
    }
    episodeFrame=requestAnimationFrame(advanceEpisode);
  }
  function syncEpisode(){
    const c=words[state.lang];
    setText(episodeButton,autoplay?'Ⅱ '+c.pause:'▶ '+c.play);
    episodeButton.setAttribute('aria-label',c.episode+' · '+(autoplay?c.pause:c.play));
    const active=autoplay&&inView&&!dragging&&!document.hidden;
    if(active&&!episodeFrame){previous=0;episodeFrame=requestAnimationFrame(advanceEpisode)}
    if(!active&&episodeFrame){cancelAnimationFrame(episodeFrame);episodeFrame=0}
  }
  function refresh(){
    renderLanguage();renderTime();syncEpisode();labelPhase();paintLoop();syncLoop();
  }
  refresh();
  slider.addEventListener('pointerdown',()=>{dragging=true;syncEpisode()});
  function release(){
    if(!dragging)return;
    dragging=false;syncEpisode();
  }
  window.addEventListener('pointerup',release);
  window.addEventListener('pointercancel',release);
  window.addEventListener('blur',release);
  slider.addEventListener('keydown',e=>{
    if(/^(Arrow|Home|End|Page)/.test(e.key)){autoplay=false;syncEpisode()}
  });
  slider.addEventListener('input',()=>{
    state.time=slider.valueAsNumber;held=0;
    renderTime();
  });
  root.addEventListener('click',e=>{
    const original=e.target.closest('[data-inspect]');
    if(original){showOriginals(original.dataset.inspect);return;}
    const button=e.target.closest('button');
    if(!button)return;
    if(button.dataset.event){state.time=times[button.dataset.event];held=0;autoplay=false}
    else if(button===episodeButton)autoplay=!autoplay;
    else if(button.classList.contains('pc-run'))state.playing=!state.playing;
    else if(button.hasAttribute('data-phase')){
      state.phase=Number(button.dataset.phase);phaseClock=phaseLength[state.phase]*.85;state.playing=false;
    }
    else if(button.classList.contains('pc-close')){$('.pc-inspect').close();return;}
    renderTime(true);syncEpisode();labelPhase();paintLoop();syncLoop();
  });
  window.addEventListener('flit-language',refresh);
  if('IntersectionObserver' in window){
    new IntersectionObserver(([entry])=>{inView=entry.isIntersecting;syncEpisode()}).observe($('.pc-episode-body'));
    new IntersectionObserver(([entry])=>{visible=entry.isIntersecting;syncLoop()}).observe($('.pc-system'));
  }
  document.addEventListener('visibilitychange',()=>{syncEpisode();syncLoop()});
  motionPreference.addEventListener('change',e=>{if(e.matches){autoplay=false;syncEpisode();state.playing=false;labelPhase();syncLoop()}});
})();
