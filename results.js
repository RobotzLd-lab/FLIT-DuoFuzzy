(() => {
  "use strict";
  const rows = {"np4":[["RRT-Connect",0.1531,2.6602,2.6602,100.0],["Informed RRT*",0.4605,1.6119,1.2846,100.0],["PRM*",1.5975,2.1363,1.6065,68.0],["BIT*",0.127,1.4089,0.5248,100.0],["AIT*",0.1097,1.4997,0.5274,100.0],["EIT*",0.0242,1.4534,0.5214,100.0],["FIT*",0.0203,1.3654,0.5509,100.0],["FLIT*",0.0177,1.2866,0.4857,100.0]],"np8":[["RRT-Connect",0.1606,3.415,3.415,100.0],["Informed RRT*",1.4831,2.6152,2.3353,93.0],["PRM*",0.5997,2.6842,2.2186,96.0],["BIT*",0.1173,2.6141,1.3484,100.0],["AIT*",0.1045,2.6217,1.3614,100.0],["EIT*",0.0187,2.5495,1.2379,100.0],["FIT*",0.0182,2.5401,1.243,100.0],["FLIT*",0.0117,2.1237,0.6795,100.0]],"np16":[["RRT-Connect",0.5146,5.1229,5.1229,100.0],["Informed RRT*",null,null,null,0.0],["PRM*",1.0372,4.2677,3.4293,94.0],["BIT*",0.1553,4.1314,2.5883,100.0],["AIT*",0.242,4.3672,3.1584,100.0],["EIT*",0.0397,4.4721,2.9026,100.0],["FIT*",0.0326,4.1219,2.7978,100.0],["FLIT*",0.0177,3.4753,2.3171,100.0]],"rr4":[["RRT-Connect",0.1125,1.9767,1.9767,100.0],["Informed RRT*",0.4117,1.8747,1.7168,99.0],["PRM*",0.4588,1.826,1.7819,95.0],["BIT*",0.3215,1.7612,1.54,100.0],["AIT*",0.1083,1.839,1.4507,100.0],["EIT*",0.079,1.7381,1.4343,100.0],["FIT*",0.082,1.7713,1.4733,100.0],["FLIT*",0.0705,1.5215,1.3236,100.0]],"rr8":[["RRT-Connect",0.294,3.7311,3.7311,100.0],["Informed RRT*",1.5316,3.3313,3.1746,92.0],["PRM*",4.4585,5.0834,4.6437,55.0],["BIT*",1.2411,3.5781,3.0277,93.0],["AIT*",0.5384,3.6346,2.5548,100.0],["EIT*",0.1648,3.2551,2.3065,100.0],["FIT*",0.1617,3.1534,2.2986,100.0],["FLIT*",0.1169,2.4983,1.8955,100.0]],"rr16":[["RRT-Connect",1.1079,7.4777,7.4777,100.0],["Informed RRT*",8.8504,8.5902,8.5902,55.0],["PRM*",null,null,null,23.0],["BIT*",null,null,null,32.0],["AIT*",9.2121,9.9442,7.7907,57.0],["EIT*",0.6093,7.5587,4.5862,99.0],["FIT*",0.5642,7.3924,4.6425,100.0],["FLIT*",0.349,5.2767,3.5035,100.0]],"dw4":[["RRT-Connect",0.1303,2.6221,2.6221,100.0],["Informed RRT*",0.445,2.0735,1.8354,99.0],["PRM*",1.0451,3.0949,2.3543,90.0],["BIT*",0.2347,2.0956,1.4994,100.0],["AIT*",0.1969,2.1779,1.3811,100.0],["EIT*",0.0438,2.3117,1.2483,100.0],["FIT*",0.0434,2.0992,1.3444,100.0],["FLIT*",0.0288,1.8688,0.9446,100.0]],"dw8":[["RRT-Connect",0.2336,3.3692,3.3692,100.0],["Informed RRT*",0.4407,3.2372,2.9164,100.0],["PRM*",1.0265,4.5097,3.3281,97.0],["BIT*",0.2873,3.2708,2.4081,100.0],["AIT*",0.2427,3.3843,2.3111,100.0],["EIT*",0.0563,3.7412,2.194,100.0],["FIT*",0.0536,3.5384,2.2424,100.0],["FLIT*",0.0315,2.7083,1.7116,100.0]],"dw16":[["RRT-Connect",0.4357,4.4302,4.4302,100.0],["Informed RRT*",1.2871,6.0137,5.3645,94.0],["PRM*",1.1112,7.2311,6.0914,88.0],["BIT*",0.3613,5.6059,3.66,100.0],["AIT*",0.3849,6.4667,3.6665,100.0],["EIT*",0.1854,7.2031,3.7158,100.0],["FIT*",0.0997,6.2243,3.7171,100.0],["FLIT*",0.0402,3.98,2.6269,100.0]],"ge4":[["RRT-Connect",0.0706,1.7244,1.7244,100.0],["Informed RRT*",null,null,null,40.0],["PRM*",1.0523,1.6258,1.4727,71.0],["BIT*",0.0852,1.2412,0.8557,100.0],["AIT*",0.0405,1.2287,0.8419,100.0],["EIT*",0.015,1.3136,0.8148,100.0],["FIT*",0.0139,1.2903,0.8299,100.0],["FLIT*",0.01,1.1236,0.7546,100.0]],"ge8":[["RRT-Connect",0.8933,3.4234,3.4234,92.0],["Informed RRT*",null,null,null,9.0],["PRM*",null,null,null,23.0],["BIT*",1.9204,2.0555,1.6009,61.0],["AIT*",0.5045,1.6656,1.2692,100.0],["EIT*",0.1031,1.6758,1.1398,100.0],["FIT*",0.055,1.726,1.1448,100.0],["FLIT*",0.015,1.5185,0.9038,100.0]],"ge16":[["RRT-Connect",0.0978,3.6524,3.6524,100.0],["Informed RRT*",null,null,null,0.0],["PRM*",1.0387,3.459,3.0006,99.0],["BIT*",0.1188,3.0659,2.2334,100.0],["AIT*",0.1256,3.2339,2.339,100.0],["EIT*",0.0723,2.8985,2.2514,97.0],["FIT*",0.0661,2.8122,2.2122,95.0],["FLIT*",0.0231,2.5108,2.0347,100.0]]};
  const root = document.getElementById("results");
  if (!root) return;

  const files = "assets/results/";
  const scenes = {
    np: ["Narrow Passage", "狭窄通道", [2.5, 3.5, 5]],
    rr: ["Random Rectangles", "随机矩形", [1.5, 6, 12]],
    dw: ["Dividing Walls", "分隔墙", [2, 2.5, 3]],
    ge: ["Goal Enclosure", "目标围栏", [1.5, 3, 6]]
  };
  const methods = {rrtc:"RRT-Connect", infrrt:"Informed RRT*", prm:"PRM*", bit:"BIT*", ait:"AIT*", eit:"EIT*", fit:"FIT*", flit:"FLIT*"};
  // Stroke colors of the shared PDF legend, in the order used in its plot.
  const plotColors = {rrtc:"#4a5a68",infrrt:"#8a2be2",prm:"#fa8072",bit:"#ffd700",ait:"#ffa500",eit:"#20b2aa",fit:"#228b22",flit:"#1625ff"};
  const timeLimit = seconds => tr("Time limit: ", "时间上限：") + seconds + " s";
  const robotStats = {
    aloha: { flit:[47,21.24], fit:[34,23.22], eit:[14,24.25] },
    g1: { flit:[32,31.29], fit:[19,32.86], eit:[19,36.98] }
  };
  const settings = {scene:"ge",dimension:8,metric:1,baseline:"FIT*",sort:null,descending:false,map:"np"};
  const tr = (en, zh) => document.documentElement.lang.startsWith("zh") ? zh : en;
  const sceneName = id => tr(...scenes[id]);
  const robotName = id => id === "aloha" ? tr("Dual-arm tomato transfer · 12D","双臂番茄转移 · 12D") : tr("Unitree G1 shelf exchange · 14D","宇树 G1 双臂置物架交换 · 14D");
  const link = (url,name) => '<a class="rx-link" target="_blank" rel="noopener" href="'+url+'">'+name+' <span aria-hidden="true">↗</span></a>';
  const fields = () => [tr("Planner","规划器"),tr("Initial path time (s)","初始路径时间（秒）"),tr("Initial path cost","初始路径代价"),tr("Final path cost","最终路径代价"),tr("Success rate","成功率")];
  const display = (value,index) => value===null ? "∞" : index===4 ? value+"%" : value.toFixed(4);
  const allPlanners = Object.keys(plotColors);
  const simulationPlanners = allPlanners.filter(id=>["rrtc","eit","fit","flit"].includes(id));
  const idForName = Object.fromEntries(allPlanners.map(id=>[methods[id],id]));
  const iconPaths = {
    play:'<path fill="currentColor" stroke="none" d="M6 3.5v17l14-8.5z"/>',
    replay:'<path d="M4 11a8 8 0 1 1 1.5 6.5M3 5v6h6"/>',
    stop:'<rect x="5" y="5" width="14" height="14" rx="2" fill="currentColor" stroke="none"/>',
    loading:'<path d="M20 12a8 8 0 1 1-8-8"/>',
    expand:'<path d="M15 3h6v6m0-6-7 7M9 21H3v-6m0 6 7-7"/>',
    close:'<path d="m5 5 14 14m0-14L5 19"/>'
  };
  function icon(name) {
    return '<svg class="rx-icon rx-icon-'+name+'" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.15" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">'+iconPaths[name]+'</svg>';
  }
  const command = (type,label) => icon(type)+'<span>'+label+'</span>';

  function select(name,title,choices) {
    return '<label class="rx-select"><span>'+title+'</span><select data-setting="'+name+'">'+Object.entries(choices).map(([value,text]) =>
      '<option value="'+value+'"'+(String(settings[name])===value?' selected':'')+'>'+text+'</option>').join("")+'</select></label>';
  }
  function comparison(data){
    const metric=settings.metric,actual=data.find(row=>row[0]==="FLIT*"),baseline=data.find(row=>row[0]===settings.baseline);
    const first=actual[metric],second=baseline[metric];
    const finite=[first,second].filter(Number.isFinite);
    const limit = metric===4 ? 100 : Math.max(...finite,0);
    const score=row=>{
      const val=row[metric],width=limit && val!==null ? val/limit*100 : 0;
      return '<div class="rx-score" style="--rx-series:'+plotColors[idForName[row[0]]]+'"><span>'+row[0]+'</span><b>'+display(val,metric)+'</b><div class="rx-track'+(val===null?' rx-infinite':'')+'"><i style="width:'+width+'%"></i></div></div>';
    };
    let difference;
    if(second===null) difference=tr("The baseline median is infinite. FLIT* has a finite median.","该基线在这项指标上的中位数为无穷大，FLIT* 的中位数为有限值。");
    else if(metric===4) {
      const points=first-second;
      difference=points===0?tr("Both planners solved "+first+" of 100 runs.","两个规划器均在 100 次运行中成功 "+first+" 次。"):
        tr("FLIT* solved "+points+" more of the 100 runs (+"+points+" percentage points).","FLIT* 在 100 次运行中多成功 "+points+" 次，成功率高出 "+points+" 个百分点。");
    } else {
      const reduction=(1-first/second)*100,delta=(second-first).toFixed(4),pct=reduction.toFixed(2)+"%";
      difference=metric===1?tr("FLIT* reduced median initial path time by <strong>"+delta+" s ("+pct+")</strong>.","FLIT* 的初始路径时间中位数缩短 <strong>"+delta+" 秒（"+pct+"）</strong>。"):
        tr("FLIT* reduced median "+(metric===2?"initial":"final")+" path cost by <strong>"+delta+" ("+pct+")</strong>.","FLIT* 的"+(metric===2?"初始":"最终")+"路径代价中位数降低 <strong>"+delta+"（"+pct+"）</strong>。");
    }
    const choices=Object.fromEntries(data.filter(r=>r[0]!=="FLIT*").map(r=>[r[0],r[0]]));
    return '<div class="rx-compare-panel"><h4>'+tr("Compare with FLIT*","与 FLIT* 比较")+'</h4><div class="rx-compare-inputs">'+
      select("metric",tr("Metric","指标"),Object.fromEntries(fields().slice(1).map((s,i)=>[i+1,s])))+
      select("baseline",tr("Baseline","基线规划器"),choices)+'</div>'+
      '<div class="rx-scores">'+score(baseline)+score(actual)+'</div><p class="rx-insight" aria-live="polite">'+difference+'</p></div>';
  }
  function table(data,title){
    const sorted=settings.sort===null?data:[...data].sort((a,b)=>{
      const i=settings.sort;
      const first=a[i]??Infinity,second=b[i]??Infinity;
      const order=i===0?first.localeCompare(second):first===second?0:first<second?-1:1;
      return settings.descending?-order:order;
    });
    const reset=settings.sort===null?"":'<button class="rx-order-reset" type="button" data-reset-sort>'+command("replay",tr("Legend order","恢复图例顺序"))+'</button>';
    return '<div class="rx-tablewrap" role="region" aria-label="'+title+'" tabindex="0">'+reset+'<table><thead><tr>'+fields().map((s,i)=>{
      const active=settings.sort===i;
      return '<th scope="col"'+(active?' aria-sort="'+(settings.descending?'descending':'ascending')+'"':'')+'><button type="button" data-sort="'+i+'" title="'+tr('Sort by ','排序：')+s+'">'+s+' <span aria-hidden="true">'+(active?(settings.descending?'↓':'↑'):'↕')+'</span></button></th>';
    }).join("")+'</tr></thead><tbody>'+sorted.map(row=>'<tr'+(row[0]==="FLIT*"?' class="rx-ours"':'')+'><th scope="row">'+row[0]+'</th>'+row.slice(1).map((v,i)=>'<td>'+display(v,i+1)+'</td>').join("")+'</tr>').join("")+'</tbody></table></div>';
  }
  const dimensions = [4,8,16];
  function dimensionPicker() {
    const choices = dimensions.map(d =>
      `<label><input type="radio" name="benchmark-dimension" data-setting="dimension" value="${d}" ${settings.dimension===d?"checked":""}><span>${d}D</span></label>`
    ).join("");
    return `<fieldset class="rx-dimensions"><legend>${tr("Dimension","空间维度")}</legend><div>${choices}</div></fieldset>`;
  }
  function benchmarks() {
    const {scene,dimension}=settings, task=scene+dimension, data=rows[task];
    const time=scenes[scene][2][dimensions.indexOf(dimension)];
    const geometryButtons=Object.keys(scenes).map(key=>'<button type="button" data-scene="'+key+'" aria-pressed="'+(key===scene)+'"><span class="rx-map-disc"><img loading="lazy" width="48" height="48" src="'+files+'scenes/scene-'+key+'.svg" alt=""></span><span class="rx-map-name">'+sceneName(key)+'</span></button>').join("");
    const title=sceneName(scene)+" · "+dimension+"D";
    return '<div class="rx-head"><h3>'+tr("Simulation benchmarks","仿真基准实验")+'</h3><p class="rx-bench-summary"><span>'+tr("Four layouts in 4D, 8D and 16D, with 100 runs per planner per task.","四种布局均测试 4、8、16 维，每项任务中每个规划器运行 100 次。")+'</span><span class="rx-summary-compact">'+tr("4 maps · 4/8/16D · 100 runs/planner/task","4 种布局 · 4/8/16D · 100 次/规划器/任务")+'</span></p></div>'+
      '<div class="rx-controls"><div class="rx-scenes" role="group" aria-label="'+tr("Geometry","几何布局")+'">'+geometryButtons+'</div>'+dimensionPicker()+'</div>'+
      '<div class="rx-grid"><figure class="rx-chart"><div class="rx-chart-title"><h4>'+title+'</h4><span>'+timeLimit(time)+'</span></div>'+
      '<a href="'+files+'benchmark/'+task+'.pdf?v=better" target="_blank" rel="noopener" aria-label="'+tr("Open original benchmark plot","打开基准实验原图")+'"><img loading="lazy" decoding="async" width="1000" height="782" src="'+files+'benchmark/'+task+'.webp?v=better" alt="'+tr("Success rate and median best path cost over time","随时间变化的成功率与当前最优路径代价中位数")+'"></a>'+
      '<ul class="rx-legend" aria-label="'+tr("Planner color legend","各规划器的颜色图例")+'">'+Object.entries(plotColors).map(([id,color])=>'<li><span aria-hidden="true" style="--rx-swatch:'+color+'"></span>'+methods[id]+'</li>').join("")+'</ul>'+
      '<figcaption>'+tr("The upper plot shows success rate. The lower plot shows median best path cost. Markers show median initial time and cost. Time is logarithmic. Shading and error bars show 99% confidence intervals.","上图为累计成功率，下图为当前最优路径代价中位数。标记点对应初始路径的时间与代价中位数，横轴为对数时间。阴影和误差棒均为 99% 置信区间。")+
      '</figcaption><div class="rx-links">'+link(files+'benchmark/'+task+'.pdf?v=better',tr("Figure PDF","图表 PDF"))+'</div></figure>'+
      '<div class="rx-comparison">'+comparison(data)+table(data,title)+'<p class="rx-note">'+tr("Time and cost are medians across all 100 runs, with unsolved runs counted as ∞.","时间与路径代价取全部 100 次运行的中位数，未求解的运行记作 ∞。")+'</p></div></div>';
  }

  function robotResults(scene){
    const trials=robotStats[scene],seconds=scene==="aloha"?5:8,pdf=files+"robot/"+scene+".pdf";
    const label=(scene==="aloha"?tr("Dual-arm","双臂机器人"):tr("Unitree G1","宇树 G1"))+" · "+tr("Success rate and solution cost","成功率与路径代价");
    return '<div class="rx-robot-evidence"><figure class="rx-distribution"><h4>'+label+'</h4><a target="_blank" rel="noopener" aria-label="'+label+'" href="'+pdf+'"><img loading="lazy" width="1320" height="1019" src="'+files+"robot/"+scene+'.webp" alt="'+robotName(scene)+' · '+label+'"></a><figcaption>'+
      tr("Bars include all 50 trials. Each dot is a successful trial.","柱图统计全部 50 次试验，每个散点对应一次成功试验。")+'</figcaption>'+link(pdf,tr("Original figure PDF","原始图表 PDF"))+'</figure>'+
      '<div class="rx-robotstats"><h4>'+tr("Planning trials","规划试验")+'</h4><p>'+tr("50 runs per planner","每个规划器运行 50 次")+" · "+timeLimit(seconds)+'</p><div class="rx-tablewrap"><table><thead><tr><th>'+tr("Planner","规划器")+'</th><th>'+tr("Solved","成功次数")+'</th><th>'+tr("Success","成功率")+'</th><th>'+tr("Median cost (rad)","代价中位数（弧度）")+'</th></tr></thead><tbody>'+
      allPlanners.filter(id=>trials[id]).map(id=>{
        const [n,c]=trials[id];
        return '<tr'+(id==="flit"?' class="rx-ours"':'')+'><th scope="row">'+methods[id]+'</th><td>'+n+'/50</td><td>'+n*2+'%</td><td>'+c.toFixed(2)+'</td></tr>';
      }).join("")+'</tbody></table></div><p class="rx-note">'+tr("Median cost uses only successful trials.","代价中位数仅统计成功试验。")+'</p></div></div>';
  }
  function timeCaption() {
    return '<span class="rx-solve-slot"><span class="rx-solve-label" hidden></span></span>';
  }
  function simulationSceneButtons(selected) {
    return '<div class="rx-scene-field"><span id="rx-switch-label">'+tr("Switch scene","切换场景")+'</span><div class="rx-map-switcher" role="group" aria-labelledby="rx-switch-label">'+Object.keys(scenes).map(id=>
      '<button type="button" data-map="'+id+'" aria-pressed="'+(id===selected)+'"><img loading="lazy" width="38" height="38" src="'+files+'scenes/scene-'+id+'.svg" alt=""><span>'+sceneName(id)+'</span></button>'
    ).join("")+'</div></div>';
  }
  function gallery(scene,robot) {
    const group=robot?scene:"simulation",name=robot?robotName(scene):sceneName(scene);
    const planners=robot?allPlanners:simulationPlanners;
    const picker=robot?'<h4 id="rx-'+scene+'-heading">'+name+'</h4>':simulationSceneButtons(scene);
    return '<div class="rx-gallery" id="rx-gallery-'+group+'" data-gallery="'+group+'"><div class="rx-gallery-head">'+picker+
      '<div class="rx-playback"><button type="button" data-play>'+command("play",tr("Play together","整组播放"))+'</button><button type="button" data-stop disabled>'+command("stop",tr("Stop","停止"))+'</button></div></div>'+
      '<div class="rx-filmstrip'+(robot?' rx-filmstrip-robots':'')+'" role="region" tabindex="0" aria-label="'+name+'">'+
      (robot?'<div class="rx-robot-track"><video muted playsinline loop preload="none" hidden aria-hidden="true"></video>':'')+planners.map(id=>{
        const file=scene+"-"+id,src=posterUrl(file,!robot);
        const canvas='<canvas width="'+(robot?224:799)+'" height="'+(robot?398:799)+'" hidden aria-hidden="true"></canvas>';
        return '<figure class="rx-film'+(id==="flit"?' rx-flit-film':'')+'"><button type="button" data-zoom="'+file+'" aria-label="'+tr("Enlarge ","放大 ")+name+' · '+methods[id]+'"><img loading="lazy" decoding="async" width="'+(robot?540:799)+'" height="'+(robot?960:799)+'" data-gif="'+file+'" src="'+src+'" alt="'+name+' · '+methods[id]+'">'+canvas+'<span class="rx-expand-disc" aria-hidden="true">'+icon("expand")+'</span></button><figcaption><span>'+methods[id]+'</span>'+(robot?"":timeCaption())+'</figcaption></figure>';
      }).join("")+(robot?'</div>':'')+'</div></div>';
  }
  function simulations(){
    return '<div class="rx-head"><h3>'+tr("The search in 2D representation","搜索过程的二维表示")+'</h3></div>'+gallery(settings.map,false);
  }
  function robots(){
    return '<div class="rx-head"><h3>'+tr("Physical robots","实机实验")+'</h3></div>'+gallery("aloha",true)+gallery("g1",true)+
      '<div class="rx-hardware-stats">'+robotResults("aloha")+robotResults("g1")+'</div>';
  }
  // gifFrame is the first visible path in the original GIF (zero-based).
  // seconds is the corresponding MP4 planner's Time when Cost first becomes finite.
  const firstPaths = {
    np:{rrtc:null, eit:{gifFrame:84,seconds:"0.1395"}, fit:{gifFrame:55,seconds:"0.0916"}, flit:{gifFrame:11,seconds:"0.0229"}},
    rr:{rrtc:{gifFrame:66,seconds:"0.1139"}, eit:{gifFrame:68,seconds:"0.1156"}, fit:{gifFrame:43,seconds:"0.0714"}, flit:{gifFrame:10,seconds:"0.0363"}},
    dw:{rrtc:null, eit:{gifFrame:105,seconds:"0.1761"}, fit:{gifFrame:79,seconds:"0.1331"}, flit:{gifFrame:38,seconds:"0.0712"}},
    ge:{rrtc:null, eit:{gifFrame:59,seconds:"0.0981"}, fit:{gifFrame:52,seconds:"0.0857"}, flit:{gifFrame:9,seconds:"0.0191"}}
  };
  const robotRevision="?v=10s-15fps";
  function playbackRevision(key){
    return ["aloha-eit","aloha-rrtc","aloha-row"].includes(key)?robotRevision+"-r2":robotRevision;
  }
  function posterUrl(key,simulation){
    return simulation ? files+"frames/"+key+"-start.webp" : "assets/editorial/stream/"+key+"-start.webp";
  }
  function originalUrl(key,simulation){
    return files+"original/"+key+".gif"+(simulation?"":playbackRevision(key));
  }
  const simulationFormat={frameCount:120,fps:15,framesPerSheet:6,columns:3};
  const robotFormat={frameCount:150,fps:15,framesPerSheet:15,columns:5};
  function resetFrameView(img){
    const target=img.parentElement;
    const surface=target.querySelector("canvas"),badge=img.closest("figure,dialog").querySelector(".rx-solve-label");
    target.classList.remove("rx-solved","rx-no-solution");delete target.dataset.frame;
    surface.hidden=true;img.hidden=false;
    if(badge){badge.hidden=true;badge.textContent="";badge.removeAttribute("title");delete badge.dataset.state;}
  }
  function markFrame(view,index,finished,refresh=false){
    if(!view.badge)return;
    const path=view.firstPath;
    if(path && index>=path.gifFrame && (refresh||!view.parent.classList.contains("rx-solved"))){
      view.parent.classList.add("rx-solved");view.badge.dataset.state="solved";
      view.badge.title=tr("Planner time in the source video when the first path was found.","原始视频中，规划器首次找到路径时的计时读数。");
      view.badge.innerHTML='<span class="rx-outcome"><span class="rx-outcome-icon" aria-hidden="true">✓</span>'+tr("Initial path found","已找到初始路径")+'</span><span class="rx-time-readout"><span>'+tr("Initial time:","初始时间：")+'</span> <strong>'+path.seconds+' '+tr("s","秒")+'</strong></span>';
      view.badge.hidden=false;
    }else if(finished && !path){
      view.parent.classList.add("rx-no-solution");view.badge.dataset.state="unsolved";
      view.badge.title=tr("The planner found no path during this run.","规划器在本次运行中未找到路径。");
      view.badge.innerHTML='<span class="rx-outcome"><span class="rx-outcome-icon" aria-hidden="true">×</span>'+tr("No solution","无解")+'</span>';
      view.badge.hidden=false;
    }
  }
  // Download in frame order across all four planners. Queue compressed WebPs
  // separately from decoding: a single decoded sheet occupies about 15 MiB.
  function simulationBuffer(views){
    const {frameCount,framesPerSheet,fps}=simulationFormat;
    const count=Math.ceil(frameCount/framesPerSheet),started=performance.now();
    const controller=new AbortController(),downloads=new Map();
    const lanes=Array(6).fill(Promise.resolve());
    const groups=[];
    for(let chunk=0;chunk<count;chunk++){
      const group=views.map(({key},i)=>{
        const url=files+"frames/"+key+"-"+chunk+".webp";
        const lane=(chunk*views.length+i)%lanes.length;
        const request=lanes[lane].then(async()=>{
          if(controller.signal.aborted)return null;
          const response=await fetch(url,{signal:controller.signal});
          return response.ok?response.blob():null;
        }).catch(()=>null); // A normal image load can retry a failed prefetch.
        lanes[lane]=request;
        downloads.set(url,request);
        return request;
      });
      groups.push(Promise.all(group));
    }
    async function prime(){
      // Start after at least three complete groups. On slow connections wait
      // until the estimated remaining transfer fits inside the playback time.
      for(let n=1;n<=count;n++){
        await groups[n-1];
        if(controller.signal.aborted)return;
        const remaining=(performance.now()-started)*(count-n)/n;
        if(n>=3 && remaining<0.85*1000*frameCount/fps)return;
      }
    }
    return {ready:prime(),downloads,close(){controller.abort();downloads.clear();}};
  }
  function sheetSource(key,simulation,buffer){
    const {frameCount,framesPerSheet,columns}=simulation?simulationFormat:robotFormat;
    const width=simulation?799:224,height=simulation?799:398;
    const directory=files+(simulation?"frames/":"robot-frames/");
    const sheets=new Map();
    let closed=false;
    async function decode(chunk){
      const url=directory+key+"-"+chunk+".webp"+(simulation?"":playbackRevision(key));
      if(buffer){
        const blob=await buffer.downloads.get(url);
        if(closed)throw new Error("Playback closed");
        if(blob)return createImageBitmap(blob);
      }
      const image=new Image();
      image.src=url;
      await image.decode();
      return image;
    }
    function drop(chunk){
      sheets.get(chunk).then(image=>image.close?.(),()=>{});
      sheets.delete(chunk);
    }
    function load(chunk){
      if(!sheets.has(chunk)){
        const ready=decode(chunk);
        ready.catch(()=>{});
        sheets.set(chunk,ready);
      }
      return sheets.get(chunk);
    }
    return {
      async read(index){
        const chunk=Math.floor(index/framesPerSheet),image=await load(chunk);
        if(!closed){
          const next=(chunk+1)*framesPerSheet<frameCount?chunk+1:simulation?null:0;
          for(const n of sheets.keys())if(n!==chunk&&n!==next)drop(n);
          if(next!==null)load(next);
        }
        const slot=index%framesPerSheet;
        return {image,x:(slot%columns)*width,y:Math.floor(slot/columns)*height,width,height};
      },
      close(){closed=true;for(const chunk of sheets.keys())drop(chunk);}
    };
  }

  // The full-size robot viewer decodes the original GIF. Compact sheets also
  // work from file: URLs and in browsers without an animated-image decoder.
  function originalGifSource(key){
    const fallback=sheetSource(key,false),abort=new AbortController();
    let decoder,opening,closed=false;
    async function open(){
      try{
        if(location.protocol==="file:"||!window.ImageDecoder||!await ImageDecoder.isTypeSupported("image/gif"))return null;
        const response=await fetch(originalUrl(key,false),{signal:abort.signal});
        if(!response.ok)throw new Error("GIF "+response.status);
        const data=await response.arrayBuffer();
        if(closed)return null;
        decoder=new ImageDecoder({type:"image/gif",data,preferAnimation:true});
        await decoder.tracks.ready;
        return decoder;
      }catch{return null;}
    }
    return {
      async read(index){
        opening??=open();
        const full=await opening;
        if(full&&!closed){
          try{
            const {image}=await full.decode({frameIndex:index});
            return {image,x:0,y:0,width:image.displayWidth,height:image.displayHeight,release:()=>image.close()};
          }catch{
            if(!closed){decoder?.close();decoder=null;opening=Promise.resolve(null);}
          }
        }
        if(closed)throw new Error("Playback closed");
        return fallback.read(index);
      },
      close(){closed=true;abort.abort();decoder?.close();fallback.close();}
    };
  }

  function setButton(button,glyph,label){
    button.innerHTML=command(glyph,label);
  }
  class PlaybackControls {
    constructor(area,modal){
      this.area=area;this.modal=modal;
      this.play=area.querySelector(modal?"[data-zoom-replay]":"[data-play]");
      this.stop=area.querySelector(modal?"[data-zoom-stop]":"[data-stop]");
    }
    setState(state){
      this.state=state;this.area.dataset.playback=state;
      this.updateControls();
    }
    updateControls(){
      const state=this.state;
      this.play.disabled=state==="loading";
      this.stop.disabled=!["playing","loading","paused"].includes(state);
      if(state==="loading")setButton(this.play,"loading",tr("Loading…","加载中…"));
      else if(state==="error")setButton(this.play,"replay",tr("Retry playback","重试播放"));
      else if(this.modal)setButton(this.play,"replay",tr("Replay","重新播放"));
      else if(state==="idle")setButton(this.play,"play",tr("Play together","整组播放"));
      else setButton(this.play,"replay",tr("Replay together","整组重播"));
      if(state==="paused")setButton(this.stop,"play",tr("Continue","继续"));
      else setButton(this.stop,"stop",tr("Stop","停止"));
      if(this.modal)this.area.querySelector(".rx-modal-status").textContent=state==="error"?tr("Frame playback unavailable. Open the original GIF below.","帧播放不可用，可打开下方原始 GIF。"):"";
    }
    relabel(){this.updateControls();}
  }
  class FramePlayer extends PlaybackControls {
    constructor(area,images,modal=false){
      super(area,modal);
      this.views=images.map(img=>{
        const key=img.dataset.gif,[scene,planner]=key.split("-");
        const simulation=Boolean(scenes[scene]),parent=img.parentElement,canvas=parent.querySelector("canvas");
        canvas.width=simulation?799:modal?540:224;
        canvas.height=simulation?799:modal?960:398;
        return {key,simulation,img,parent,canvas,ctx:canvas.getContext("2d",{alpha:false}),
          badge:simulation?img.closest("figure,dialog").querySelector(".rx-solve-label"):null,
          firstPath:simulation?firstPaths[scene][planner]:null};
      });
      this.loop=!this.views[0].simulation;
      this.format=this.views[0].simulation?simulationFormat:robotFormat;
      this.sources=[];this.version=0;this.frame=-1;this.dueAt=null;
      this.setState("idle");
    }
    cancelPending(){
      clearTimeout(this.timer);this.version++;
    }
    releaseSources(){
      this.sources.forEach(source=>source.close());this.sources=[];
      this.buffer?.close();this.buffer=null;
    }
    dispose(){
      this.warmup?.disconnect();this.observer?.disconnect();this.cancelPending();this.releaseSources();
    }
    restart(startFrame=0,afterFirst="playing"){
      this.dispose();
      this.frame=startFrame-1;this.originAt=null;this.dueAt=null;this.afterFirst=afterFirst;
      if(!this.modal&&this.views[0].simulation&&location.protocol!=="file:"&&window.createImageBitmap){
        this.buffer=simulationBuffer(this.views);
      }
      this.sources=this.views.map(v=>this.modal&&!v.simulation?originalGifSource(v.key):sheetSource(v.key,v.simulation,this.buffer));
      this.views.forEach(v=>resetFrameView(v.img));
      this.setState("loading");this.schedule();
    }
    togglePause(){
      if(this.state==="paused"){
        if(this.originAt!==null){
          const pausedFor=performance.now()-this.pausedAt;
          this.originAt+=pausedFor;this.dueAt+=pausedFor;
        }
        this.afterFirst="playing";
        this.setState(this.dueAt===null?"loading":"playing");this.schedule();
      }else if(this.state==="playing"||this.state==="loading"){
        this.cancelPending();this.pausedAt=performance.now();this.setState("paused");
      }
    }
    schedule(){
      const version=this.version;
      this.timer=setTimeout(()=>this.advance(version),Math.max(0,(this.dueAt??0)-performance.now()));
    }
    finish(){
      this.views.forEach(v=>markFrame(v,this.frame,true));
      this.releaseSources();this.setState("ended");
    }
    frameStartMs(index){
      // GIF frame delays have centisecond precision.
      return Math.round(index*100/this.format.fps)*10;
    }
    nextFrame(){
      const next=this.frame+1;
      if(next>=this.format.frameCount||this.originAt===null)return next;
      const elapsed=performance.now()-this.originAt;
      if(elapsed-this.frameStartMs(next)<180)return next;
      // If decoding falls behind, all views catch up together. Always present
      // the exact first-path frame so that the scientific cue stays aligned.
      let target=next;
      while(target+1<this.format.frameCount&&this.frameStartMs(target+1)<=elapsed)target++;
      for(const view of this.views){
        const cue=view.firstPath?.gifFrame;
        if(cue>=next&&cue<target)target=cue;
      }
      return target;
    }
    async advance(version){
      if(version!==this.version)return;
      const next=this.nextFrame(),wrap=next===this.format.frameCount;
      if(wrap&&!this.loop){this.finish();return;}
      const index=wrap?0:next;
      // A late load must never paint over a pause, scene change or replay.
      // Drawing all views in one task gives the entire comparison a shared frame.
      const decoded=[];
      try{
        const reads=this.sources.map(async (source,j)=>{decoded[j]=await source.read(index);});
        if(this.buffer&&this.originAt===null)reads.push(this.buffer.ready);
        await Promise.all(reads);
        if(version!==this.version)return;
        this.views.forEach((v,j)=>{
          const frame=decoded[j];
          v.ctx.drawImage(frame.image,frame.x,frame.y,frame.width,frame.height,0,0,v.canvas.width,v.canvas.height);
          v.canvas.hidden=false;v.img.hidden=true;v.parent.dataset.frame=String(index);
          markFrame(v,index,false);
        });
        this.frame=index;
        const now=performance.now();
        if(wrap){
          const cycle=this.frameStartMs(this.format.frameCount);
          this.originAt+=Math.max(1,Math.floor((now-this.originAt)/cycle))*cycle;
        }
        this.originAt??=now-this.frameStartMs(index);
        this.dueAt=Math.max(this.originAt+this.frameStartMs(index+1),now+10);
        if(this.afterFirst==="ended"){this.finish();return;}
        if(this.afterFirst==="paused"){
          this.afterFirst="playing";this.pausedAt=now;this.setState("paused");return;
        }
        if(this.state==="loading")this.setState("playing");
        this.schedule();
      }catch{
        if(version===this.version){this.releaseSources();this.setState("error");}
      }finally{
        decoded.forEach(frame=>frame?.release?.());
      }
    }
    relabel(){
      this.updateControls();
      if(this.frame>=0)this.views.forEach(v=>markFrame(v,this.frame,this.state==="ended",true));
    }
  }

  // A whole robot row is one stream. The eight panels therefore share
  // a decoded frame, including during a seek, pause or loop.
  class RobotPlayer extends PlaybackControls {
    constructor(area,images,modal){
      super(area,modal);
      this.views=images.map(img=>({key:img.dataset.gif,img,parent:img.parentElement}));
      this.video=modal?document.createElement("video"):area.querySelector(".rx-robot-track video");
      if(modal){
        this.video.hidden=true;
        resetFrameView(this.views[0].img);
        this.views[0].parent.append(this.video);
      }
      this.video.muted=true;this.video.playsInline=true;this.video.loop=true;
      this.video.preload="none";
      this.clip=modal?this.views[0].key:area.dataset.gallery+"-row";
      this.inView=true;this.wantsPlay=false;
      this.events=new AbortController();
      const options={signal:this.events.signal};
      this.video.addEventListener("loadedmetadata",()=>{
        if(this.seekAfterLoad>0)this.video.currentTime=this.seekAfterLoad;
        this.seekAfterLoad=0;this.syncPlayback();
      },options);
      const reveal=()=>{
        if(this.video.readyState<2||this.video.seeking)return;
        this.video.hidden=false;
        this.views.forEach(view=>{view.img.hidden=true;});
        this.setState(this.wantsPlay?"playing":"paused");
      };
      this.video.addEventListener("loadeddata",reveal,options);
      this.video.addEventListener("seeked",reveal,options);
      this.video.addEventListener("error",()=>{this.setState("error");},options);
      document.addEventListener("visibilitychange",()=>this.syncPlayback(),options);
      this.setState("idle");
    }
    get frame(){return Math.min(robotFormat.frameCount-1,Math.floor(this.video.currentTime*robotFormat.fps));}
    syncPlayback(){
      if(!this.video.hasAttribute("src")||this.state==="error"||this.seekAfterLoad>0)return;
      const visible=this.inView&&!document.hidden&&(this.modal||!root.querySelector("dialog[open]"));
      if(!visible||!this.wantsPlay){this.video.pause();return;}
      this.video.play().catch(error=>{
        if(error.name!=="AbortError"&&!this.events.signal.aborted)this.setState("error");
      });
    }
    async restart(startFrame=0,afterFirst="playing"){
      this.wantsPlay=afterFirst!=="paused";
      const startTime=startFrame/robotFormat.fps;
      if(!this.video.hasAttribute("src")||this.state==="error"){
        this.seekAfterLoad=startTime;
        this.setState("loading");
        const url=files+"playback/"+this.clip+".mp4"+playbackRevision(this.clip);
        // The local preview server can serve files without byte-range seeking.
        // A single enlarged clip is small enough to seek from a local blob.
        if(this.modal&&["localhost","127.0.0.1"].includes(location.hostname)&&!this.blobUrl){
          try{
            const response=await fetch(url,{signal:this.events.signal});
            if(!response.ok)throw new Error(String(response.status));
            const blob=await response.blob();
            if(this.events.signal.aborted)return;
            this.blobUrl=URL.createObjectURL(blob);
          }catch{
            if(!this.events.signal.aborted)this.setState("error");
            return;
          }
        }
        this.video.preload="auto";
        this.video.src=this.blobUrl||url;
      }else if(this.video.readyState>=1)this.video.currentTime=startTime;
      else this.seekAfterLoad=startTime;
      this.setState(this.video.readyState<2?"loading":this.wantsPlay?"playing":"paused");
      this.syncPlayback();
    }
    togglePause(){
      this.wantsPlay=!this.wantsPlay;
      this.setState(this.wantsPlay?"playing":"paused");this.syncPlayback();
    }
    dispose(){
      this.observer?.disconnect();this.events.abort();this.video.pause();
      this.video.removeAttribute("src");this.video.load();
      if(this.blobUrl)URL.revokeObjectURL(this.blobUrl);
      if(this.modal)this.video.remove();
      this.views.forEach(view=>{view.img.hidden=false;});
    }
  }
  const nativeRobots=!!document.createElement("video").canPlayType('video/mp4; codecs="avc1.640028"');
  const galleries=new Map();
  // A smooth jump to a later section should not start every intervening player.
  let lastScroll = -Infinity;
  window.addEventListener("scroll",()=>{lastScroll=performance.now();},{passive:true});
  function afterScroll(callback){
    let timer;
    function check(){
      const remaining=130-(performance.now()-lastScroll);
      if(remaining>0)timer=setTimeout(check,remaining);
      else callback();
    }
    timer=setTimeout(check,80);
    return ()=>clearTimeout(timer);
  }
  function registerGallery(group){
    const area=root.querySelector('[data-gallery="'+group+'"]');
    const images=[...area.querySelectorAll("[data-gif]")];
    const native=group!=="simulation"&&nativeRobots;
    const player=native?new RobotPlayer(area,images,false):new FramePlayer(area,images);
    galleries.set(group,player);
    const autoplay=!matchMedia("(prefers-reduced-motion: reduce)").matches && !navigator.connection?.saveData;
    if("IntersectionObserver" in window&&(native||autoplay)){
      // Fetch just the first four compressed sheets before the simulation enters view.
      if(group==="simulation" && autoplay && !navigator.connection?.saveData){
        let cancelWarmup;
        player.warmup=new IntersectionObserver(entries=>{
          cancelWarmup?.();
          if(!entries[entries.length-1].isIntersecting)return;
          cancelWarmup=afterScroll(()=>{
            if(!area.isConnected||player.state!=="idle"||document.hidden)return;
            player.warmup.disconnect();
            for(const img of images){
              const first=new Image();
              first.fetchPriority="low";
              first.src=files+"frames/"+img.dataset.gif+"-0.webp";
            }
          });
        },{rootMargin:"450px 0px"});
        player.warmup.observe(area.querySelector(".rx-filmstrip"));
      }
      let cancelStart;
      player.observer=new IntersectionObserver(entries=>{
        const visible=entries[entries.length-1].isIntersecting;
        if(native)player.inView=visible;
        cancelStart?.();
        if(visible&&autoplay&&player.state==="idle"){
          cancelStart=afterScroll(()=>{
            if(area.isConnected&&player.state==="idle")player.restart();
          });
        }else if(native)player.syncPlayback();
      },{threshold:0});
      player.observer.observe(area.querySelector(".rx-filmstrip"));
    }
  }
  function clipTitle(key){
    const [scene,planner]=key.split("-");
    return (scenes[scene]?sceneName(scene):robotName(scene))+" · "+methods[planner];
  }
  let enlarged,modalPlayer;
  function enlarge(file,button){
    const [scene]=file.split("-"),dialog=root.querySelector("dialog"),img=dialog.querySelector("img");
    const simulation=Boolean(scenes[scene]),group=galleries.get(simulation?"simulation":scene);
    const title=clipTitle(file);
    dialog.querySelector("h3").textContent=title;img.alt=title;img.dataset.gif=file;
    img.src=simulation?posterUrl(file,true):files+"media/"+file+".jpg"+robotRevision;
    dialog.querySelector(".rx-solve-slot").hidden=!simulation;
    dialog.querySelector("a").href=originalUrl(file,simulation);
    enlarged=button;dialog.showModal();
    galleries.forEach(p=>p.syncPlayback?.());
    modalPlayer?.dispose();
    modalPlayer=!simulation&&nativeRobots?new RobotPlayer(dialog,[img],true):new FramePlayer(dialog,[img],true);
    const initialState=group.state==="ended"?"ended":group.state==="paused"?"paused":"playing";
    modalPlayer.restart(Math.max(0,group.frame),initialState);
  }

  function resultsMarkup(){
    return '<div class="rx-inner"><header class="rx-intro"><h2>'+tr("Experiments","实验结果")+'</h2><p>'+tr("FLIT* solved all 1,200 simulation runs. On all 12 tasks, it achieved the lowest median time to the initial path and the lowest median final path cost.","FLIT* 在全部 1,200 次仿真中找到路径。在 12 项任务中，首解时间和最终路径代价的中位数均为各规划器中最低。")+'</p></header><article id="rx-benchmark">'+benchmarks()+'</article><article id="rx-simulation">'+simulations()+'</article><article id="rx-robots">'+robots()+'</article></div>'+
      '<dialog class="rx-zoom" aria-labelledby="rx-zoom-heading"><div class="rx-zoom-head"><h3 id="rx-zoom-heading"></h3><div class="rx-zoom-actions"><button type="button" data-zoom-replay>'+command("replay",tr("Replay","重新播放"))+'</button><button type="button" data-zoom-stop disabled>'+command("stop",tr("Stop","停止"))+'</button><button type="button" data-close>'+command("close",tr("Close","关闭"))+'</button></div></div><div class="rx-modal-frame"><img alt=""><canvas width="799" height="799" hidden aria-hidden="true"></canvas></div>'+timeCaption()+'<p class="rx-modal-status" role="status"></p><a class="rx-link" target="_blank" rel="noopener">'+tr("Open original GIF","打开原始 GIF")+' ↗</a></dialog>';
  }
  function populate(){
    root.innerHTML=resultsMarkup();
    registerGallery("simulation");registerGallery("aloha");registerGallery("g1");
    const dialog=root.querySelector("dialog");
    dialog.addEventListener("close",()=>{if(dialog.open)return;modalPlayer?.dispose();modalPlayer=null;dialog.querySelector("img").removeAttribute("src");enlarged?.focus({preventScroll:true});galleries.forEach(p=>p.syncPlayback?.());});
    dialog.addEventListener("click",e=>{if(e.target!==dialog)return;const r=dialog.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)dialog.close();});
  }
  function refreshBenchmark(focus){
    const section=root.querySelector("#rx-benchmark");
    section.innerHTML=benchmarks();if(focus) section.querySelector(focus)?.focus({preventScroll:true});
  }
  function selectSimulationScene(id){
    if(settings.map!==id){
      galleries.get("simulation").dispose();
      settings.map=id;
      const section=root.querySelector("#rx-simulation");
      section.innerHTML=simulations();registerGallery("simulation");
      section.querySelector('[data-map="'+id+'"]').focus({preventScroll:true});
    }
    galleries.get("simulation").restart();
  }
  root.addEventListener("click",e=>{
    const b=e.target.closest("button");
    if(!b)return;
    if(b.dataset.map){selectSimulationScene(b.dataset.map);return;}
    if(b.dataset.scene){
      settings.scene=b.dataset.scene;refreshBenchmark('[data-scene="'+settings.scene+'"]');return;
    }
    if(b.hasAttribute("data-reset-sort")){
      settings.sort=null;settings.descending=false;refreshBenchmark('[data-sort="0"]');return;
    }
    if(b.hasAttribute("data-sort")){
      const col=Number(b.dataset.sort);
      settings.descending=settings.sort===col?!settings.descending:col===4;
      settings.sort=col;refreshBenchmark('[data-sort="'+col+'"]');return;
    }
    if(b.dataset.zoom){enlarge(b.dataset.zoom,b);return;}
    if(b.hasAttribute("data-zoom-replay")){modalPlayer?.restart();return;}
    if(b.hasAttribute("data-zoom-stop")){modalPlayer?.togglePause();return;}
    if(b.hasAttribute("data-close")){root.querySelector("dialog").close();return;}
    const el=b.closest("[data-gallery]");if(!el)return;
    const player=galleries.get(el.dataset.gallery);
    if(b.hasAttribute("data-play"))player.restart();
    else if(b.hasAttribute("data-stop"))player.togglePause();
  });
  root.addEventListener("change",e=>{
    const key=e.target.dataset.setting;
    if(!key||!(key in settings))return;
    settings[key]=key==="dimension"||key==="metric"?Number(e.target.value):e.target.value;
    const focus='[data-setting="'+key+'"]'+(key==="dimension"?":checked":"");
    refreshBenchmark(focus);
  });
  function refreshLanguage(){
    // Keep the live canvases, sources and clocks in place during translation.
    const fresh=document.createElement("template");fresh.innerHTML=resultsMarkup();
    const staticBlocks=[".rx-intro","#rx-benchmark","#rx-simulation>.rx-head","#rx-robots>.rx-head",".rx-scene-field","#rx-aloha-heading","#rx-g1-heading",".rx-hardware-stats"];
    for(const selector of staticBlocks)root.querySelector(selector).replaceWith(fresh.content.querySelector(selector));
    for(const player of galleries.values()){
      const area=player.area,strip=area.querySelector(".rx-filmstrip");
      const group=area.dataset.gallery,name=group==="simulation"?sceneName(settings.map):robotName(group);
      strip.setAttribute("aria-label",name);
      for(const view of player.views){
        const title=clipTitle(view.key);
        view.img.alt=title;view.parent.setAttribute("aria-label",tr("Enlarge ","放大 ")+title);
      }
      player.relabel();
    }
    const dialog=root.querySelector("dialog");
    setButton(dialog.querySelector("[data-close]"),"close",tr("Close","关闭"));
    dialog.querySelector("a").textContent=tr("Open original GIF","打开原始 GIF")+" ↗";
    if(modalPlayer){
      const view=modalPlayer.views[0],title=clipTitle(view.key);
      dialog.querySelector("h3").textContent=title;view.img.alt=title;modalPlayer.relabel();
    }
  }
  window.addEventListener("flit-language",refreshLanguage);
  window.addEventListener("flit-robot",e=>{
    if(!["aloha","g1"].includes(e.detail?.platform))return;
    const row=root.querySelector("#rx-gallery-"+e.detail.platform);
    requestAnimationFrame(()=>row.scrollIntoView({block:"start",behavior:matchMedia("(prefers-reduced-motion: reduce)").matches?"instant":"smooth"}));
  });
  populate();
})();


