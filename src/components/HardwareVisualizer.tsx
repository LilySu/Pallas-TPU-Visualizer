import React, { useEffect, useState } from 'react';
import { HardwareState } from '../types';
import { 
  Cpu, 
  Layers, 
  Zap, 
  HelpCircle, 
  Activity, 
  Network, 
  RefreshCw,
  Database,
  Grid
} from 'lucide-react';

interface HardwareVisualizerProps {
  state: HardwareState;
}

export default function HardwareVisualizer({ state }: HardwareVisualizerProps) {
  const [systolicCells, setSystolicCells] = useState<number[]>(Array(64).fill(0));

  // Systolic Array active animation timer
  useEffect(() => {
    let interval: any;
    if (state.mxuStatus === 'active') {
      interval = setInterval(() => {
        setSystolicCells(prev => 
          prev.map(() => Math.random() > 0.4 ? Math.floor(Math.random() * 5) + 1 : 0)
        );
      }, 150);
    } else {
      setSystolicCells(Array(64).fill(0));
    }
    return () => clearInterval(interval);
  }, [state.mxuStatus]);

  // Data path rendering helper
  const isPathActive = (from: string, to: string) => {
    return state.activeDataPath?.from === from && state.activeDataPath?.to === to;
  };

  return (
    <div className="flex flex-col h-full bg-slate-950 p-4 font-sans text-slate-100 overflow-y-auto">
      {/* Visualizer Status Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 bg-slate-900 border border-slate-800 p-3 rounded-lg mb-4 shadow-md">
        <div className="flex items-center gap-2">
          <span className="flex h-2.5 w-2.5 relative">
            <span className={`animate-ping absolute inline-flex h-full w-full rounded-full opacity-75 ${state.isRunning ? 'bg-amber-400' : 'bg-emerald-400'}`}></span>
            <span className={`relative inline-flex rounded-full h-2.5 w-2.5 ${state.isRunning ? 'bg-amber-500' : 'bg-emerald-500'}`}></span>
          </span>
          <span className="text-xs font-mono font-bold tracking-wider text-slate-300">
            {state.isRunning ? 'HARDWARE EXECUTION SIMULATION RUNNING' : 'TPU7x HARDWARE STATE: IDLE'}
          </span>
        </div>
        <div className="flex items-center gap-3 text-[11px] font-mono text-slate-400">
          <div>Cores: <span className="text-emerald-400 font-bold">1 Tensor Core | 1 SparseCore</span></div>
          <div>Arch: <span className="text-cyan-400 font-bold">Ironwood v7x</span></div>
        </div>
      </div>

      {/* Main Schematic Grid */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 flex-1">
        
        {/* LEFT COLUMN: OFF-CHIP HBM TENSORS (Grid span 3) */}
        <div className="xl:col-span-3 flex flex-col bg-slate-900 border border-slate-800 rounded-xl p-3.5 shadow-lg relative overflow-hidden group">
          <div className="absolute top-0 right-0 w-24 h-24 bg-gradient-to-bl from-blue-500/5 to-transparent rounded-bl-full pointer-events-none"></div>
          
          <div className="flex items-center gap-2 mb-3">
            <Database className="w-4 h-4 text-blue-400" />
            <h3 className="text-xs font-mono font-semibold text-blue-300 uppercase tracking-wider">Off-Chip HBM</h3>
          </div>

          <div className="text-[10px] text-slate-500 mb-4 leading-relaxed">
            High Bandwidth Memory holding full dataset arrays. Access is managed through async TPU DMA queues.
          </div>

          {/* Declared HBM Buffers */}
          <div className="flex-1 space-y-2.5">
            {state.hbmBuffers.length === 0 ? (
              <div className="h-full flex items-center justify-center border border-dashed border-slate-800 rounded-lg py-12 text-slate-600 text-[11px] font-mono">
                No active global tensors
              </div>
            ) : (
              state.hbmBuffers.map((buf, i) => {
                const isActiveSrc = state.activeDataPath?.from === 'HBM' && state.activeDataPath?.label?.includes(buf.name);
                const isActiveDest = state.activeDataPath?.to === 'HBM' && state.activeDataPath?.label?.includes(buf.name);
                const highlightClass = isActiveSrc 
                  ? 'border-blue-500 bg-blue-950/30 shadow-md shadow-blue-950/20 scale-[1.01]' 
                  : isActiveDest 
                  ? 'border-cyan-500 bg-cyan-950/30 shadow-md shadow-cyan-950/20 scale-[1.01]' 
                  : 'border-slate-800 bg-slate-950/40';

                return (
                  <div key={i} className={`p-2.5 rounded-lg border transition-all ${highlightClass}`}>
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-xs font-bold text-slate-200">{buf.name}</span>
                      <span className="text-[9px] font-mono bg-blue-500/10 text-blue-400 border border-blue-500/20 px-1 rounded">
                        HBM
                      </span>
                    </div>
                    <div className="grid grid-cols-2 gap-1 text-[10px] font-mono text-slate-400 mt-2 border-t border-slate-800/60 pt-1.5">
                      <div>Shape: <span className="text-slate-300">{buf.shape}</span></div>
                      <div>Type: <span className="text-slate-300">{buf.dtype}</span></div>
                    </div>
                    {/* Animated transfer status */}
                    {(isActiveSrc || isActiveDest) && (
                      <div className="mt-2 bg-slate-900 rounded p-1 text-[9px] font-mono text-cyan-400 flex items-center gap-1">
                        <span className="animate-spin text-cyan-400">⚡</span>
                        <span>{isActiveSrc ? 'DMA Reading' : 'DMA Writing...'}</span>
                      </div>
                    )}
                  </div>
                );
              })
            )}
          </div>
        </div>

        {/* MIDDLE COLUMN: ON-CHIP TPU7x CORE (Grid span 9) */}
        <div className="xl:col-span-9 flex flex-col bg-slate-900 border border-slate-800 rounded-xl p-4 shadow-lg relative">
          
          {/* Chip border glow */}
          <div className="absolute inset-0 border border-emerald-500/10 rounded-xl pointer-events-none"></div>
          
          <div className="flex items-center justify-between mb-4 pb-2 border-b border-slate-800/80">
            <div className="flex items-center gap-2">
              <Cpu className="w-5 h-5 text-emerald-400" />
              <div>
                <h3 className="text-xs font-mono font-bold text-slate-200 uppercase tracking-wide">Google Ironwood Core (TPU7x)</h3>
                <span className="text-[9px] font-mono text-slate-500">Local Hardware Exec Subsystem</span>
              </div>
            </div>
            {/* Active DMA channels info */}
            <div className="flex gap-2">
              <span className="px-2 py-0.5 text-[9px] font-mono bg-emerald-500/15 text-emerald-400 rounded-md border border-emerald-500/20">
                DMA Engine: ACTIVE
              </span>
              <span className="px-2 py-0.5 text-[9px] font-mono bg-cyan-500/15 text-cyan-400 rounded-md border border-cyan-500/20">
                SRAM Banks: 32MB VMEM | 2MB SMEM
              </span>
            </div>
          </div>

          {/* Subsystem Layout */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 flex-1">
            
            {/* VMEM & SMEM MEMORY CORES (Left within core, span 5) */}
            <div className="lg:col-span-5 flex flex-col gap-4">
              
              {/* VMEM SRAM BANKS */}
              <div className="bg-slate-950/80 border border-slate-800/80 rounded-xl p-3 flex-1">
                <div className="flex items-center justify-between mb-2 pb-1 border-b border-slate-850">
                  <div className="flex items-center gap-1.5">
                    <Grid className="w-3.5 h-3.5 text-emerald-400" />
                    <span className="text-[11px] font-mono font-bold text-emerald-300 uppercase">VMEM SRAM Banks</span>
                  </div>
                  <span className="text-[9px] font-mono text-slate-500">Vector Workspace</span>
                </div>

                <div className="space-y-2 max-h-[190px] overflow-y-auto">
                  {state.vmemBuffers.length === 0 ? (
                    <div className="h-24 flex items-center justify-center text-slate-700 text-[10px] font-mono border border-dashed border-slate-900 rounded-lg">
                      No buffers allocated in VMEM
                    </div>
                  ) : (
                    state.vmemBuffers.map((buf, i) => {
                      const isActiveOperand = state.activeDataPath?.label?.includes(buf.name);
                      let statusBadge = '';
                      let ringGlow = 'border-slate-850 bg-slate-900/40';

                      if (buf.status === 'ready') {
                        statusBadge = 'bg-emerald-500/20 text-emerald-400 border-emerald-500/30';
                        if (isActiveOperand) ringGlow = 'border-amber-500 bg-amber-950/20 ring-1 ring-amber-500/50';
                      } else if (buf.status === 'loading') {
                        statusBadge = 'bg-cyan-500/20 text-cyan-400 border-cyan-500/30 animate-pulse';
                        ringGlow = 'border-cyan-500 bg-cyan-950/20';
                      } else {
                        statusBadge = 'bg-slate-800 text-slate-500 border-slate-700';
                      }

                      return (
                        <div key={i} className={`p-2 rounded-lg border transition-all ${ringGlow}`}>
                          <div className="flex items-center justify-between text-[11px]">
                            <span className="font-mono font-semibold text-slate-300">{buf.name}</span>
                            <span className={`text-[8px] font-mono px-1 rounded uppercase tracking-wider border ${statusBadge}`}>
                              {buf.status}
                            </span>
                          </div>
                          
                          {/* Mini Details */}
                          <div className="flex justify-between items-center text-[9px] font-mono text-slate-500 mt-1">
                            <span>Shape: <span className="text-slate-400">{buf.shape}</span></span>
                            <span>Type: <span className="text-slate-400">{buf.dtype}</span></span>
                          </div>

                          {/* Loading DMA Progress Bar */}
                          {buf.status === 'loading' && (
                            <div className="w-full bg-slate-900 rounded-full h-1 mt-1.5 overflow-hidden">
                              <div className="bg-cyan-400 h-1 rounded-full animate-progress" style={{ width: '70%' }}></div>
                            </div>
                          )}
                        </div>
                      );
                    })
                  )}
                </div>
              </div>

              {/* SMEM SCALAR REGISTERS */}
              <div className="bg-slate-950/80 border border-slate-800/80 rounded-xl p-3 h-[120px] flex flex-col justify-between">
                <div className="flex items-center justify-between mb-2 pb-1 border-b border-slate-850 shrink-0">
                  <div className="flex items-center gap-1.5">
                    <Activity className="w-3.5 h-3.5 text-purple-400" />
                    <span className="text-[11px] font-mono font-bold text-purple-300 uppercase">SMEM Scalar Memory</span>
                  </div>
                  <span className="text-[9px] font-mono text-slate-500">Regs</span>
                </div>

                <div className="flex-1 overflow-y-auto space-y-1.5">
                  {state.smemBuffers.length === 0 && state.semaphores.length === 0 ? (
                    <div className="h-full flex items-center justify-center text-slate-700 text-[10px] font-mono border border-dashed border-slate-900 rounded-lg py-2">
                      Empty Scalar Workspace
                    </div>
                  ) : (
                    <div className="grid grid-cols-2 gap-1.5">
                      {state.smemBuffers.map((buf, i) => (
                        <div key={`s-${i}`} className="bg-slate-900/60 border border-slate-850 p-1.5 rounded flex items-center justify-between text-[10px] font-mono">
                          <span className="text-slate-400 text-[9px] truncate" title={buf.name}>{buf.name}</span>
                          <span className="text-purple-400 font-bold">{buf.sizeBytes === 4 ? '0' : 'init'}</span>
                        </div>
                      ))}
                      {state.semaphores.map((sem, i) => (
                        <div key={`sem-${i}`} className="bg-purple-950/25 border border-purple-800/40 p-1.5 rounded flex items-center justify-between text-[10px] font-mono">
                          <span className="text-purple-300 text-[9px] truncate" title={sem.name}>🔑 {sem.name}</span>
                          <span className="text-purple-400 font-bold">{sem.value}</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>

            </div>

            {/* HIGH-SPEED COMPUTE CORES (Right within core, span 7) */}
            <div className="lg:col-span-7 flex flex-col gap-4">
              
              {/* TENSOR CORE (MXU Matrix Systolic Unit) */}
              <div className="bg-slate-950/80 border border-slate-800/80 rounded-xl p-3 flex-1 flex flex-col">
                <div className="flex items-center justify-between mb-2 pb-1 border-b border-slate-850 shrink-0">
                  <div className="flex items-center gap-1.5">
                    <Grid className="w-3.5 h-3.5 text-amber-500" />
                    <div>
                      <span className="text-[11px] font-mono font-bold text-amber-400 uppercase">Systolic Tensor Core MXU</span>
                      <span className="text-[8px] font-mono text-slate-500 ml-2">(256x256 elements)</span>
                    </div>
                  </div>
                  <span className={`px-1.5 py-0.5 text-[8px] font-mono border rounded ${state.mxuStatus === 'active' ? 'bg-amber-500/20 text-amber-400 border-amber-500/30 animate-pulse' : 'bg-slate-900 text-slate-500 border-slate-800'}`}>
                    {state.mxuStatus === 'active' ? 'COMPUTING' : 'STANDBY'}
                  </span>
                </div>

                {/* Systolic Array Visualizer */}
                <div className="flex-1 flex flex-col justify-center items-center py-2">
                  <div className="grid grid-cols-8 gap-0.5 max-w-[200px] w-full aspect-square bg-slate-900/60 p-1.5 rounded-lg border border-slate-850">
                    {systolicCells.map((val, i) => {
                      let color = 'bg-slate-850';
                      if (val === 1) color = 'bg-amber-950 border border-amber-800/30';
                      if (val === 2) color = 'bg-amber-800 border border-amber-600/40';
                      if (val === 3) color = 'bg-amber-600';
                      if (val === 4) color = 'bg-amber-400 shadow-md shadow-amber-500/20';
                      if (val === 5) color = 'bg-amber-300 shadow-lg shadow-amber-400/40';

                      return (
                        <div 
                          key={i} 
                          className={`rounded-sm transition-all duration-300 ${color}`}
                          style={{ minHeight: '16px' }}
                        ></div>
                      );
                    })}
                  </div>
                  <span className="text-[9px] font-mono text-slate-500 mt-2 text-center">
                    {state.mxuStatus === 'active' ? '⚡ 256x256 systolic multiply executing 65,536 FMA/cycle' : 'Standby mode: awaiting inputs in VMEM banks'}
                  </span>
                </div>
              </div>

              {/* VECTOR ALU & SPARSE_CORE PANEL */}
              <div className="grid grid-cols-2 gap-4 h-[120px] shrink-0">
                
                {/* Vector ALU */}
                <div className="bg-slate-950/80 border border-slate-800/80 rounded-xl p-3 flex flex-col justify-between">
                  <div className="flex items-center justify-between pb-1 border-b border-slate-850">
                    <span className="text-[10px] font-mono font-bold text-slate-300 uppercase">Vector ALU</span>
                    <span className={`w-2 h-2 rounded-full ${state.mxuStatus === 'active' && state.activeDataPath?.label?.includes('vector') ? 'bg-amber-400 animate-pulse' : 'bg-slate-800'}`}></span>
                  </div>
                  <div className="flex-1 flex flex-col items-center justify-center gap-1">
                    <Zap className={`w-5 h-5 ${state.mxuStatus === 'active' && state.activeDataPath?.label?.includes('vector') ? 'text-amber-400 animate-bounce' : 'text-slate-600'}`} />
                    <span className="text-[9px] font-mono text-slate-500 text-center">Elementwise ALU (Add/ReLU)</span>
                  </div>
                </div>

                {/* SparseCore Hardware */}
                <div className={`bg-slate-950/80 border rounded-xl p-3 flex flex-col justify-between transition-all ${state.sparseCoreStatus === 'active' ? 'border-purple-500 shadow-md shadow-purple-950/20' : 'border-slate-800/80'}`}>
                  <div className="flex items-center justify-between pb-1 border-b border-slate-850">
                    <span className="text-[10px] font-mono font-bold text-purple-300 uppercase">SparseCore</span>
                    <span className={`px-1 py-0.2 text-[7px] font-mono rounded ${state.sparseCoreStatus === 'active' ? 'bg-purple-500/20 text-purple-300 border border-purple-500/30' : 'bg-slate-900 text-slate-500'}`}>
                      {state.sparseCoreStatus === 'active' ? 'ACTIVE' : 'IDLE'}
                    </span>
                  </div>
                  <div className="flex-1 flex flex-col items-center justify-center gap-1">
                    <Network className={`w-5 h-5 ${state.sparseCoreStatus === 'active' ? 'text-purple-400 animate-pulse' : 'text-slate-600'}`} />
                    <span className="text-[9px] font-mono text-slate-500 text-center">Sparse Gather/Embedding Lookup</span>
                  </div>
                </div>

              </div>

            </div>

          </div>

          {/* Active Data Path Logs / Interactive Console */}
          <div className="mt-4 bg-slate-950 border border-slate-850 p-3 rounded-lg flex items-center gap-3">
            <div className="bg-slate-900 border border-slate-800 p-1.5 rounded shrink-0">
              <Activity className="w-4 h-4 text-cyan-400" />
            </div>
            <div className="flex-1">
              <div className="text-[9px] font-mono text-slate-500 uppercase tracking-wider">Active Bus Operations</div>
              <div className="text-xs font-mono text-slate-200 mt-0.5">
                {state.activeDataPath ? (
                  <span className="text-slate-300">
                    <span className="text-emerald-400 font-bold">[{state.activeDataPath.from}]</span>
                    <span className="text-slate-500 px-1">---&gt;</span>
                    <span className="text-cyan-400 font-bold">[{state.activeDataPath.to}]</span>
                    <span className="text-slate-400 ml-2">({state.activeDataPath.label})</span>
                  </span>
                ) : (
                  <span className="text-slate-500">Standby. No active bus operations traveling across system channels.</span>
                )}
              </div>
            </div>
          </div>

        </div>

      </div>
    </div>
  );
}
