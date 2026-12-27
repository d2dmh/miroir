// The model and WASM runtime are the only artifacts read here. Photographs stay in memory.
let runtime, session
const side = 384
const modelBlock = 22760488
const runtimeSize = 11210254
const progress = message => self.postMessage({message})

// A cold mobile connection can stall on one part, even after the other
// downloads have finished. Restart only that part. Progress is measured
// by each buffer's high-water mark so a retry is never counted twice.
async function inflate(url, destination, report) {
  const local=url instanceof ArrayBuffer
  let high=0
  for(let attempt=0;attempt<(local?1:3);attempt++){
    const controller=new AbortController()
    let timer,notice,reader
    const watch=()=>{
      clearTimeout(timer)
      clearTimeout(notice)
      if(local)return
      timer=setTimeout(()=>controller.abort(),[15000,22000,81000][attempt])
      if(attempt===2)notice=setTimeout(()=>progress('连接较慢，还在等待剩余组件'),40000)
    }
    try{
      watch()
      const target=local?null:new URL(url)
      if(attempt)target.searchParams.set('retry',String(attempt))
      const response=local?new Response(url):await fetch(target.href,{
        signal:controller.signal,cache:attempt?'reload':'force-cache',credentials:'omit'
      })
      if(!response.ok||!response.body)throw new Error('无法读取服饰识别组件')
      reader=response.body.pipeThrough(new DecompressionStream('gzip')).getReader()
      let offset=0
      for(;;){
        const {value,done}=await reader.read()
        if(done)break
        watch()
        destination.set(value,offset)
        offset+=value.length
        if(offset>high){report(offset-high);high=offset}
      }
      if(offset!==destination.length)throw new Error('识别组件不完整，请重新加载')
      return
    }catch(error){
      controller.abort()
      reader?.cancel().catch(()=>{})
      if(local||attempt===2)throw error
      progress('正在重试未下载完成的组件 · '+(attempt+1)+'/2')
      await new Promise(resolve=>setTimeout(resolve,350*(attempt+1)))
    }finally{clearTimeout(timer);clearTimeout(notice)}
  }
}

async function initialize(files) {
  if (typeof DecompressionStream !== 'function') throw new Error('此浏览器无法加载识别组件，请使用新版 Safari 或 Chrome')
  progress('正在加载服饰识别组件')
  const moduleURL = source => source instanceof ArrayBuffer
    ? 'data:text/javascript;charset=utf-8,'+encodeURIComponent(new TextDecoder().decode(source))
    : source
  runtime = await import(moduleURL(files.ort))
  // Split and stream straight into the final buffers to limit peak memory on phones.
  const bytes = new Uint8Array(modelBlock*3)
  const wasm = new Uint8Array(runtimeSize)
  let received=0, last=-1
  const report = n => {
    received += n
    const percent = Math.floor(received*100/(bytes.length+wasm.length))
    if (percent > last) {
      last = percent
      progress('加载服饰识别组件 · '+percent+'%')
    }
  }
  await Promise.all([
    inflate(files.wasm,wasm,report),
    ...files.parts.map((url,i) => inflate(url,bytes.subarray(i*modelBlock,(i+1)*modelBlock),report))
  ])
  progress('正在启动本机识别')
  runtime.env.wasm.wasmPaths = {mjs:moduleURL(files.loader)}
  runtime.env.wasm.wasmBinary = wasm.buffer
  runtime.env.wasm.numThreads = 1
  runtime.env.wasm.proxy = false
  session = await runtime.InferenceSession.create(bytes, {
    executionProviders:['wasm'], enableCpuMemArena:false, executionMode:'sequential'
  })
  runtime.env.wasm.wasmBinary = undefined
}

async function parse(rgba) {
  // The original SCHP pipeline reads BGR, with one [0,1] channel per plane.
  const area=side*side, input=new Float32Array(area*3)
  for(let i=0;i<area;i++) {
    input[i]=(rgba[4*i+2]/255-0.406)/0.225
    input[i+area]=(rgba[4*i+1]/255-0.456)/0.224
    input[i+area*2]=(rgba[4*i]/255-0.485)/0.229
  }
  const tensor = new runtime.Tensor('float32',input,[1,3,side,side])
  let logits
  try {
    logits = (await session.run({pixel_values:tensor})).logits
    const values=logits.data, labels=new Uint8Array(area), confidence=new Uint8Array(area)
    for(let p=0;p<area;p++) {
      let top=values[p], label=0
      for (let c=1;c<18;c++) {
        const v=values[p+c*area]
        if(v>top){top=v;label=c}
      }
      labels[p]=label
      if(label) {
        let denom=0
        for(let c=0;c<18;c++) denom+=Math.exp(values[p+c*area]-top)
        confidence[p]=Math.round(255/denom)
      }
    }
    self.postMessage({labels,confidence},[labels.buffer,confidence.buffer])
  } finally {
    tensor.dispose()
    logits?.dispose()
  }
}

self.onmessage = async ({data}) => {
  try {
    if (!session) await initialize(data.files)
    progress('正在分离单品')
    await parse(data.rgba)
  } catch (error) {
    self.postMessage({error:/[\u4e00-\u9fff]/.test(error.message) ? error.message : '本机识别失败，请重试或手动框选'})
  }
}
