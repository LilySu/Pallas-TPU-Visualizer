import React from 'react';
import { Cpu, Zap, Activity, Grid, BookOpen, Layers } from 'lucide-react';

export default function SpecsReference() {
  const specs = [
    { title: 'Systolic MXU', value: '256 x 256 matrix grid', desc: 'Google Ironwood TPU7x houses a 256x256 Matrix Execution Unit. In one clock cycle, it processes 65,536 fused multiply-accumulates (MACs). Inputs must be multiples of 256 to avoid padding overhead.' },
    { title: 'SparseCore Subsystem', value: 'Co-processor (Dual units)', desc: 'Excels at non-coalesced sparse memory access, performing high-bandwidth table lookups (e.g., embeddings) and scatter-gather operations directly into VMEM SRAM without tying up Tensor Core units.' },
    { title: 'VMEM (Vector Memory)', value: '32MB on-chip SRAM', desc: 'SRAM banks that store the multi-dimensional vector registers and matrices. Accessible by the Vector ALU and Tensor Core. Latency is virtually 1 cycle compared to external HBM access.' },
    { title: 'SMEM (Scalar Memory)', value: '2MB on-chip registers', desc: 'Provides extremely fast scalar register workspace. Stores grid iteration steps, scalar multipliers, loop bounds, and TPU hardware semaphores for synchronization.' },
    { title: 'HBM (High Bandwidth)', value: '96GB @ 4.8 TB/sec', desc: 'Main off-chip DRAM. All global input arrays and final output tensors live here. Directly read or written by the asynchronous DMA engine.' },
    { title: 'Hardware Semaphores', value: '32-channel barriers', desc: 'Low-latency synchronizers that prevent memory collisions. Essential in explicit double-buffered kernels to prevent the compute engine from reading a VMEM bank before the DMA engine finishes loading it.' }
  ];

  return (
    <div className="flex flex-col h-full bg-slate-950 p-4 overflow-y-auto font-sans text-slate-300">
      <div className="flex items-center gap-2 pb-3 border-b border-slate-800 shrink-0">
        <BookOpen className="w-5 h-5 text-emerald-400" />
        <div>
          <h3 className="text-sm font-mono font-bold text-slate-200 uppercase tracking-wide">TPU7x Architecture Spec Guide</h3>
          <p className="text-xs text-slate-500 mt-0.5">Specifications and compilation details for JAX Pallas TPU.</p>
        </div>
      </div>

      {/* Main Specs Bento Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3 mt-4">
        {specs.map((s, i) => (
          <div key={i} className="p-3.5 rounded-xl bg-slate-900 border border-slate-800/80 hover:border-slate-700/80 transition-all flex flex-col justify-between">
            <div>
              <div className="flex items-center justify-between">
                <span className="text-xs font-mono font-bold text-slate-200">{s.title}</span>
                <span className="text-[10px] font-mono text-emerald-400 bg-emerald-500/10 px-1.5 py-0.5 rounded border border-emerald-500/20">
                  {s.value}
                </span>
              </div>
              <p className="text-[11px] text-slate-400 mt-2 leading-relaxed">
                {s.desc}
              </p>
            </div>
          </div>
        ))}
      </div>

      {/* Low Level Compilation Steps */}
      <div className="mt-5 bg-slate-900 border border-slate-800 rounded-xl p-4">
        <h4 className="text-xs font-mono font-bold text-slate-200 uppercase tracking-wider mb-2 flex items-center gap-1.5">
          <Layers className="w-4 h-4 text-cyan-400" />
          The JAX Pallas Compilation Pipeline
        </h4>
        <div className="space-y-4 text-xs mt-3">
          <div className="flex items-start gap-3">
            <div className="w-5 h-5 rounded-full bg-cyan-950 text-cyan-400 border border-cyan-800 flex items-center justify-center font-mono font-bold text-[10px] shrink-0 mt-0.5">1</div>
            <div>
              <p className="font-semibold text-slate-200">AST Analysis & Grid Partitioning</p>
              <p className="text-[11px] text-slate-400 mt-0.5 leading-relaxed">
                The JAX compiler parses your <span className="font-mono text-cyan-300">pallas_call</span> and partitions the global arrays in HBM into tiled grids based on your declared <span className="font-mono text-cyan-300">BlockSpec</span> shapes.
              </p>
            </div>
          </div>

          <div className="flex items-start gap-3">
            <div className="w-5 h-5 rounded-full bg-cyan-950 text-cyan-400 border border-cyan-800 flex items-center justify-center font-mono font-bold text-[10px] shrink-0 mt-0.5">2</div>
            <div>
              <p className="font-semibold text-slate-200">Asynchronous DMA Lowering</p>
              <p className="text-[11px] text-slate-400 mt-0.5 leading-relaxed">
                Pallas lowers all memory allocation statements into physical SRAM registers in VMEM and SMEM, and converts explicit transfers into raw async DMA instructions on the chip.
              </p>
            </div>
          </div>

          <div className="flex items-start gap-3">
            <div className="w-5 h-5 rounded-full bg-cyan-950 text-cyan-400 border border-cyan-800 flex items-center justify-center font-mono font-bold text-[10px] shrink-0 mt-0.5">3</div>
            <div>
              <p className="font-semibold text-slate-200">Systolic Scheduling & JIT Assembly</p>
              <p className="text-[11px] text-slate-400 mt-0.5 leading-relaxed">
                Tensor computations (like <span className="font-mono text-cyan-300">mxu_matmul</span>) are compiled to physical systolic multiplication operations, and scheduled to coordinate with DMA channels so that execution latency is completely hidden.
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
