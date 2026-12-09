// 仮声 — 声の変形エンジン（位相ボコーダ＋ケプストラム包絡＋声の源の置き換え＋粒子）
const CH={just:[1,1.25,1.5],maj:[1,1.259921,1.498307],just7:[1,1.25,1.5,1.75],fifths:[1,1.5,2.25],cluster:[1,1.059463,1.122462,1.189207],oct:[.5,1,2]};
const N=1024,OS=4,STEP=N/OS,H=N/2,LAT=N-STEP,TAU=Math.PI*2;
const DEF={pitch:0,formant:0,lifter:60,wobble:0,drift:0,carrier:'none',carrierMix:0,carrierF0:110,chord:'just',smear:0,freezeGain:.8,grainMix:0,grainSize:90,grainDensity:20,grainSpread:.8,grainJitter:0,grainReverse:0,bits:16,down:1,gate:-70};

class FFT{
  constructor(n){
    this.n=n;const b=Math.log2(n);this.rev=new Uint32Array(n);
    for(let i=0;i<n;i++){let r=0;for(let j=0;j<b;j++)r|=((i>>j)&1)<<(b-1-j);this.rev[i]=r}
    this.c=new Float64Array(n/2);this.s=new Float64Array(n/2);
    for(let i=0;i<n/2;i++){this.c[i]=Math.cos(TAU*i/n);this.s[i]=Math.sin(TAU*i/n)}
  }
  run(re,im,inv){
    const n=this.n,rev=this.rev;
    for(let i=0;i<n;i++){const j=rev[i];if(j>i){let t=re[i];re[i]=re[j];re[j]=t;t=im[i];im[i]=im[j];im[j]=t}}
    for(let s=2;s<=n;s<<=1){
      const h=s>>1,st=n/s;
      for(let i=0;i<n;i+=s)for(let j=0;j<h;j++){
        const k=j*st,wr=this.c[k],wi=inv?this.s[k]:-this.s[k],a=i+j,b=a+h;
        const tr=re[b]*wr-im[b]*wi,ti=re[b]*wi+im[b]*wr;
        re[b]=re[a]-tr;im[b]=im[a]-ti;re[a]+=tr;im[a]+=ti;
      }
    }
  }
}

class Vox extends AudioWorkletProcessor{
  constructor(o){
    super();
    this.p=Object.assign({},DEF,(o&&o.processorOptions&&o.processorOptions.p)||{});
    this.frozen=false;
    const F=()=>new Float64Array(H+1);
    this.fft=new FFT(N);
    this.inF=new Float32Array(N);this.outF=new Float32Array(N);this.acc=new Float64Array(N);this.r=LAT;
    this.re=new Float64Array(N);this.im=new Float64Array(N);this.cr=new Float64Array(N);this.ci=new Float64Array(N);
    this.lp=F();this.sp=F();this.fp=F();this.aM=F();this.aF=F();this.sM=F();this.sF=F();this.env=F();this.ew=F();this.pm=F();
    this.nr=F();this.ni=F();this.bM=F();this.bF=F();this.fM=F();this.fF=F();this.bE=0;
    this.hp=new Float64Array(8*128);
    this.win=new Float64Array(N);for(let k=0;k<N;k++)this.win[k]=.5-.5*Math.cos(TAU*k/N);
    this.d=0;this.dt=0;this.dc=0;this.w=0;this.wt=0;this.wc=0;
    this.ei=0;this.g=0;this.hv=0;this.hc=0;
    this.HL=Math.floor(sampleRate*3.6);this.hi=new Float32Array(this.HL);this.hw=0;this.gr=[];this.gt=0;
    this.port.onmessage=e=>{
      const d=e.data;
      if(d.p)Object.assign(this.p,d.p);
      if(d.freeze!==undefined){
        if(d.freeze&&!this.frozen){this.fM.set(this.bM);this.fF.set(this.bF)}
        this.frozen=!!d.freeze;
      }
    };
  }

  frame(){
    const p=this.p,sr=sampleRate,fpb=sr/N,ex=TAU*STEP/N,re=this.re,im=this.im,w=this.win,fr=sr/STEP;
    // ゆっくりした揺らぎ（声質の揺らぎ＝drift、高さの揺らぎ＝wobble）
    if(--this.dc<=0){this.dt=Math.random()*2-1;this.dc=fr*(.4+Math.random()*.9)}
    this.d+=(this.dt-this.d)*.015;
    if(--this.wc<=0){this.wt=Math.random()*2-1;this.wc=fr*(.15+Math.random()*.35)}
    this.w+=(this.wt-this.w)*.05;
    const pr=Math.pow(2,(p.pitch+p.wobble*this.w*2.5)/12);
    const fo=Math.pow(2,(p.formant+p.drift*this.d*7)/12);

    for(let k=0;k<N;k++){re[k]=this.inF[k]*w[k];im[k]=0}
    this.fft.run(re,im,false);
    const aM=this.aM,aF=this.aF,lp=this.lp;
    for(let k=0;k<=H;k++){
      const r=re[k],i=im[k],m=2*Math.sqrt(r*r+i*i),ph=Math.atan2(i,r);
      let t=ph-lp[k];lp[k]=ph;t-=k*ex;
      let q=(t/Math.PI)|0;if(q>=0)q+=q&1;else q-=q&1;
      t-=Math.PI*q;aM[k]=m;aF[k]=(k+OS*t/TAU)*fpb;
    }

    // ケプストラムで声道の包絡を取り出す（lifter が小さいほど声道がぼける）
    const cr=this.cr,ci=this.ci,env=this.env;
    for(let k=0;k<=H;k++){cr[k]=Math.log(aM[k]+1e-7);ci[k]=0}
    for(let k=1;k<H;k++){cr[N-k]=cr[k];ci[N-k]=0}
    this.fft.run(cr,ci,true);
    const L=Math.max(4,Math.min(H-2,p.lifter|0));
    for(let k=L+1;k<N-L;k++){cr[k]=0;ci[k]=0}
    this.fft.run(cr,ci,false);
    for(let k=0;k<=H;k++)env[k]=Math.exp(cr[k]/N);

    // 声帯の細かい構造だけを高さ方向にずらす
    const sM=this.sM,sF=this.sF,ew=this.ew;
    sM.fill(0);sF.fill(0);
    for(let k=0;k<=H;k++){const j=Math.round(k*pr);if(j<=H){sM[j]+=aM[k]/env[k];sF[j]=aF[k]*pr}}
    // 声道の包絡を独立に伸縮して掛け戻す
    for(let k=0;k<=H;k++){
      const x=k/fo;let e;
      if(x>=H)e=env[H];else{const i=x|0,f=x-i;e=env[i]*(1-f)+env[i+1]*f}
      ew[k]=e;sM[k]*=e;
    }
    const pm=this.pm,a=p.smear;
    for(let k=0;k<=H;k++){if(a>0)sM[k]=a*pm[k]+(1-a)*sM[k];pm[k]=sM[k]}

    let Ev=0;for(let k=0;k<=H;k++){Ev+=sM[k]*sM[k];if(!sF[k])sF[k]=k*fpb}
    this.bE*=.97;
    if(Ev>this.bE){this.bE=Ev;this.bM.set(sM);this.bF.set(sF)}

    const sp=this.sp;
    for(let k=0;k<=H;k++){
      const t=(sF[k]/fpb-k)*TAU/OS+k*ex;
      sp[k]=(sp[k]+t)%TAU;
      re[k]=sM[k]*Math.cos(sp[k]);im[k]=sM[k]*Math.sin(sp[k]);
    }

    // 声の源の置き換え（息・ブザー・和音）
    const cm=p.carrier==='none'?0:p.carrierMix;
    if(cm>0){
      const nr=this.nr,ni=this.ni;nr.fill(0);ni.fill(0);
      if(p.carrier==='noise'){
        for(let k=0;k<=H;k++){const ph=Math.random()*TAU;nr[k]=ew[k]*Math.cos(ph);ni[k]=ew[k]*Math.sin(ph)}
      }else{
        const tones=p.carrier==='pulse'?[1]:(CH[p.chord]||CH.just),amp=1/Math.sqrt(tones.length);
        for(let ti=0;ti<tones.length&&ti<8;ti++){
          const f0=p.carrierF0*tones[ti];
          for(let h=1;h<128;h++){
            const f=f0*h;if(f>sr*.47)break;
            const b=f/fpb,k0=Math.round(b);if(k0>H)break;
            const id=ti*128+h;this.hp[id]=(this.hp[id]+TAU*f*STEP/sr)%TAU;
            const i=b|0,fb=b-i,e=ew[i]*(1-fb)+ew[Math.min(H,i+1)]*fb;
            nr[k0]+=amp*e*Math.cos(this.hp[id]);ni[k0]+=amp*e*Math.sin(this.hp[id]);
          }
        }
      }
      let Ec=0;for(let k=0;k<=H;k++)Ec+=nr[k]*nr[k]+ni[k]*ni[k];
      const sc=Ec>1e-14?Math.min(1e4,Math.sqrt(Ev/Ec)):0;
      for(let k=0;k<=H;k++){re[k]=re[k]*(1-cm)+nr[k]*sc*cm;im[k]=im[k]*(1-cm)+ni[k]*sc*cm}
    }

    // 凍結：直近で一番大きかった瞬間を持続させて重ねる
    if(this.frozen){
      const g=p.freezeGain,fM=this.fM,fF=this.fF,fp=this.fp;
      for(let k=0;k<=H;k++){
        const t=(fF[k]/fpb-k)*TAU/OS+k*ex;fp[k]=(fp[k]+t)%TAU;
        re[k]+=g*fM[k]*Math.cos(fp[k]);im[k]+=g*fM[k]*Math.sin(fp[k]);
      }
    }

    for(let k=H+1;k<N;k++){re[k]=0;im[k]=0}
    this.fft.run(re,im,true);
    const acc=this.acc,s2=2/(H*OS*1.5);
    for(let k=0;k<N;k++)acc[k]+=s2*w[k]*re[k];
    for(let k=0;k<STEP;k++)this.outF[k]=acc[k];
    acc.copyWithin(0,STEP);acc.fill(0,N-STEP);
    this.inF.copyWithin(0,STEP);
  }

  grain(p){
    const sr=sampleRate,HL=this.HL,hi=this.hi;
    if(--this.gt<=0){
      this.gt=sr/Math.max(.5,p.grainDensity)*(.4+Math.random()*1.2);
      if(this.gr.length<48){
        const len=Math.max(64,(p.grainSize*.001*sr)|0);
        const rt=Math.pow(2,(Math.random()*2-1)*p.grainJitter/12);
        const rev=Math.random()<p.grainReverse;
        const back=Math.min((rev?0:len*rt)+Math.random()*p.grainSpread*sr+16,HL-len*2-16);
        this.gr.push({pos:this.hw-back,rt:rev?-rt:rt,len,t:0});
      }
    }
    let s=0;
    for(let j=this.gr.length-1;j>=0;j--){
      const g=this.gr[j],wv=Math.sin(Math.PI*g.t/g.len);
      let q=g.pos%HL;if(q<0)q+=HL;
      const i0=q|0,f=q-i0;
      s+=(hi[i0]*(1-f)+hi[(i0+1)%HL]*f)*wv*wv;
      g.pos+=g.rt;
      if(++g.t>=g.len)this.gr.splice(j,1);
    }
    return s/Math.sqrt(Math.max(1,p.grainDensity*p.grainSize*.001));
  }

  process(ins,outs){
    const o=outs[0]&&outs[0][0];if(!o)return true;
    const x=ins[0]&&ins[0][0],p=this.p,n=o.length;
    const thr=Math.pow(10,p.gate/20),q=p.bits<16?Math.pow(2,p.bits-1):0,gm=p.grainMix,dn=p.down|0;
    for(let i=0;i<n;i++){
      const v=x?x[i]:0,av=v<0?-v:v;
      this.ei=av>this.ei?av:this.ei*.9996;
      this.inF[this.r]=v;
      let y=this.outF[this.r-LAT];
      if(++this.r>=N){this.r=LAT;this.frame()}
      const gt=this.ei>thr?1:0;this.g+=(gt-this.g)*(gt>this.g?.01:.0004);y*=this.g;
      if(dn>1){if(--this.hc<=0){this.hv=y;this.hc=dn}y=this.hv}
      if(q)y=Math.round(y*q)/q;
      this.hi[this.hw]=y;
      if(gm>.001)y=y*(1-gm)+this.grain(p)*gm*1.3;else if(this.gr.length)this.gr.length=0;
      this.hw=(this.hw+1)%this.HL;
      o[i]=y;
    }
    return true;
  }
}
registerProcessor('kasei-vox',Vox);
