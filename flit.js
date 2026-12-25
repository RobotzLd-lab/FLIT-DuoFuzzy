(() => {
 const one=s=>document.querySelector(s), all=s=>Array.from(document.querySelectorAll(s));
 const zh=()=>document.documentElement.lang.startsWith('zh');
 const I=(en,cn)=>zh()?cn:en;
 const reduce=window.matchMedia('(prefers-reduced-motion: reduce)');
 // The local Python server returns full files even for byte-range requests.
 // Buffer the MP4 near the viewport so native seeking works without a restart.
 const movie=one('#video video');
 if(movie){
   const poster=()=>{movie.poster=movie.dataset.poster};
   if('IntersectionObserver' in window){
     const preview=new IntersectionObserver(entries=>{
       if(!entries.some(entry=>entry.isIntersecting))return;
       preview.disconnect();
       poster();
     },{rootMargin:'1000px 0px'});
     preview.observe(movie);
   }else poster();
 }
 if(movie && ['127.0.0.1','localhost'].includes(location.hostname)){
   const prepareMovie=async()=>{
     try{
       const response=await fetch(movie.src);
       if(!response.ok) return;
       const file=await response.blob();
       const resume=!movie.paused;
       const position=movie.currentTime;
       movie.preload='metadata';
       movie.src=URL.createObjectURL(file);
       if(position) movie.currentTime=position;
       if(resume) movie.play().catch(()=>{});
     }catch{
       // Keep the original MP4 available if buffering fails.
     }
   };
   const nearby=new IntersectionObserver(entries=>{
     if(entries.some(entry=>entry.isIntersecting)){
       nearby.disconnect();
       prepareMovie();
     }
   },{rootMargin:'900px'});
   nearby.observe(movie);
 }else if(movie && !navigator.connection?.saveData && 'IntersectionObserver' in window){
   const metadata=new IntersectionObserver(entries=>{
     if(!entries[entries.length-1].isIntersecting)return;
     metadata.disconnect();
     movie.preload='metadata';
   },{rootMargin:'450px 0px'});
   metadata.observe(movie);
 }
 function paintLanguage(lang,save){
   document.documentElement.lang=lang;
   all('[data-en][data-zh]').forEach(e=>{e.textContent=zh()?e.dataset.zh:e.dataset.en});
   const toggle=one('#fl-lang');toggle.title=zh()?'Switch to English':'切换到中文';toggle.lang=zh()?'en':'zh-CN';toggle.setAttribute('aria-label',toggle.title);
   if(save)try{localStorage.setItem('flit-site-language',lang)}catch{}
   all('.fl-formula').forEach(formula => formula.setAttribute('aria-label', I('G equals the number of invalid samples divided by the total number of samples.', 'G 等于无效样本数除以总样本数。')));
   paintMaps();window.dispatchEvent(new CustomEvent('flit-language',{detail:{lang}}));
 }
 one('#fl-lang').addEventListener('click',()=>paintLanguage(zh()?'en':'zh-CN',true));
 const points = [];
 let seed = 21;
 function randomCoordinate() {
   seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
   return seed / 4294967296;
 }
 while (points.length < 120) {
   const x = randomCoordinate(), y = randomCoordinate();
   if (((x - .5) / .48) ** 2 + ((y - .5) / .40) ** 2 < 1) points.push([x, y]);
 }
 const openObstacles = [[.20, .11, .13, .18], [.68, .76, .18, .17]];
 const narrowObstacles = [...openObstacles, [.43, 0, .13, .47], [.43, .60, .13, .40]];
 const maps = [openObstacles, narrowObstacles].map((obstacles, i) => {
   const id = i ? '#fl-wall' : '#fl-open';
   const canvas = one(id + '-map');
   const hits = points.map(([x, y]) => obstacles.some(([a, b, w, h]) => x >= a && x <= a + w && y >= b && y <= b + h));
   return {canvas, ctx:canvas.getContext('2d'), figure:canvas.closest('figure'), obstacles, hits,
           count:one(id + '-count'), ratio:one(id + '-ratio'), width:0, height:0};
 });
 let sampleCount = points.length;
 let sampleFrame = 0;
 function paintMaps() {
   for (const map of maps) {
     const {canvas, ctx, width:w, height:h} = map;
     if (!w || !h) continue;
     ctx.setTransform(canvas.width / w, 0, 0, canvas.height / h, 0, 0);
     ctx.fillStyle = '#fff';
     ctx.fillRect(0, 0, w, h);
     ctx.fillStyle = '#c5c8c7';
     for (const [x, y, width, height] of map.obstacles) ctx.fillRect(x*w, y*h, width*w, height*h);
     ctx.beginPath();
     ctx.setLineDash([3.5, 3.5]);
     ctx.lineWidth = 1.2;
     ctx.strokeStyle = '#71838e';
     ctx.ellipse(.5*w, .5*h, .48*w, .40*h, 0, 0, Math.PI*2);
     ctx.stroke();
     ctx.setLineDash([]);
     const radius = Math.min(5, Math.max(1.6, w * .0048));
     const arm = radius * 1.3;
     let invalid = 0;
     for (let i = 0; i < sampleCount; i++) {
       const x = points[i][0] * w, y = points[i][1] * h;
       ctx.beginPath();
       if (map.hits[i]) {
         invalid++;
         ctx.strokeStyle = '#ae371c';
         ctx.lineWidth = Math.max(1.3, radius * .7);
         ctx.moveTo(x-arm, y-arm); ctx.lineTo(x+arm, y+arm);
         ctx.moveTo(x-arm, y+arm); ctx.lineTo(x+arm, y-arm);
         ctx.stroke();
       } else {
         ctx.fillStyle = '#375d9b';
         ctx.arc(x, y, radius, 0, Math.PI * 2);
         ctx.fill();
       }
     }
     const focus = Math.sqrt((.48*w)**2 - (.4*h)**2);
     for (const x of [.5*w - focus, .5*w + focus]) {
       ctx.fillStyle = '#151c37';
       ctx.beginPath(); ctx.arc(x, .5*h, 3, 0, Math.PI*2); ctx.fill();
     }
     const percent = sampleCount ? 100 * invalid / sampleCount : 0;
     map.ratio.textContent = sampleCount ? percent.toFixed(1) + '%' : '—';
     const count = invalid + ' / ' + sampleCount;
     map.count.textContent = I(count + ' samples invalid', count + ' 个样本无效');
     map.figure.style.setProperty('--invalid-share', percent + '%');
   }
 }
 const mapSizes = new ResizeObserver(entries => {
   for (const {target, contentRect} of entries) {
     const map = maps.find(item => item.canvas.parentElement === target);
     map.width = contentRect.width;
     map.height = contentRect.height;
     const dpr = Math.min(window.devicePixelRatio || 1, 2);
     map.canvas.width = Math.max(1, Math.round(map.width * dpr));
     map.canvas.height = Math.max(1, Math.round(map.height * dpr));
   }
   paintMaps();
 });
 for (const {canvas} of maps) mapSizes.observe(canvas.parentElement);

 let autoReplay;
 function replay() {
   autoReplay?.disconnect();
   cancelAnimationFrame(sampleFrame);
   sampleCount = reduce.matches ? points.length : 0;
   paintMaps();
   if (reduce.matches) return;
   const start = performance.now();
   function tick(time) {
     const count = Math.min(points.length, Math.floor((time - start) / 1450 * points.length));
     if (count !== sampleCount) { sampleCount = count; paintMaps(); }
     if (count < points.length) sampleFrame = requestAnimationFrame(tick);
   }
   sampleFrame = requestAnimationFrame(tick);
 }
 one('#fl-draw').addEventListener('click', replay);
 autoReplay = new IntersectionObserver(([entry]) => { if (entry.isIntersecting) replay(); }, {threshold:.35});
 autoReplay.observe(one('.fl-pair'));
 const copy=one('#fl-copy'), message=one('#fl-copy-msg');
 let clearMessage;
 copy.addEventListener('click',async()=>{
   const bib=one('#fl-bib');
   let copied=false;
   try{
     await navigator.clipboard.writeText(bib.textContent);
     copied=true;
   }catch{
     const range=document.createRange(), selection=window.getSelection();
     range.selectNodeContents(bib);
     selection.removeAllRanges();
     selection.addRange(range);
     try{copied=document.execCommand('copy')}catch{}
     if(copied) selection.removeAllRanges();
   }
   message.textContent=copied?I('Copied','已复制'):I('Selected — copy manually','已选中，请手动复制');
   clearTimeout(clearMessage);
   clearMessage=setTimeout(()=>{message.textContent=''},2600);
 });
 let ticking=false;
 function navStatus(){
   ticking=false;const y=window.scrollY,m=Math.max(1,document.documentElement.scrollHeight-window.innerHeight);
   one('#topnav').style.setProperty('--scroll',String(Math.min(1,Math.max(0,y/m))));
   let visible='';for(const id of ['method','learning','results','video','paper']){const section=document.getElementById(id);if(section.offsetHeight&&section.getBoundingClientRect().top<window.innerHeight*.4)visible=id}
   all('.fl-nav nav a').forEach(a=>{if(a.hash==='#'+visible)a.setAttribute('aria-current','location');else a.removeAttribute('aria-current')});
 }
 window.addEventListener('scroll',()=>{if(!ticking){ticking=true;requestAnimationFrame(navStatus)}},{passive:true});
 let lang='en';try{if(localStorage.getItem('flit-site-language')==='zh-CN')lang='zh-CN'}catch{}
 paintLanguage(lang,false);navStatus();
 if('IntersectionObserver' in window && !reduce.matches){
   // Start only below the fold, so deep links and the first viewport show immediately.
   const entrance=new IntersectionObserver(entries=>{
     for(const entry of entries){
       if(!entry.isIntersecting)continue;
       entry.target.removeAttribute('data-entering');
       entrance.unobserve(entry.target);
     }
   },{rootMargin:'0px 0px 5% 0px'});
   window.addEventListener('load',()=>{
     for(const heading of all('.fl-motive-copy, .fm-intro, .lt-heading, .rx-intro, .fl-paper-text')){
       if(heading.getBoundingClientRect().top<=window.innerHeight)continue;
       heading.setAttribute('data-entering','');
       entrance.observe(heading);
     }
   });
 }
})();
