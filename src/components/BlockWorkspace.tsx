import React, { useState } from 'react';
import { Block, BlockCategory, ValidationReport } from '../types';
import { 
  ArrowUp, 
  ArrowDown, 
  Trash2, 
  AlertCircle, 
  AlertTriangle,
  Move,
  Lock,
  Plus
} from 'lucide-react';

interface BlockWorkspaceProps {
  blocks: Block[];
  activeStepIndex: number | null;
  validationReport: ValidationReport;
  onUpdateBlockParams: (id: string, params: Record<string, any>) => void;
  onRemoveBlock: (id: string) => void;
  onReorderBlocks: (fromIndex: number, toIndex: number) => void;
  onAddBlockAt: (template: Omit<Block, 'id'>, index: number) => void;
}

export default function BlockWorkspace({
  blocks,
  activeStepIndex,
  validationReport,
  onUpdateBlockParams,
  onRemoveBlock,
  onReorderBlocks,
  onAddBlockAt,
}: BlockWorkspaceProps) {
  const [draggedIndex, setDraggedIndex] = useState<number | null>(null);
  const [hoveredInsertIndex, setHoveredInsertIndex] = useState<number | null>(null);

  // Map category to styles
  const getCategoryTheme = (cat: BlockCategory, isActive: boolean) => {
    const activeRing = isActive ? 'ring-4 ring-cyan-400 shadow-xl shadow-cyan-950/25 scale-[1.01] z-30' : '';
    switch (cat) {
      case 'memory':
        return {
          bg: 'bg-emerald-950/90 hover:bg-emerald-900/80',
          border: 'border-emerald-500/60',
          text: 'text-emerald-300',
          badge: 'bg-emerald-500/20 text-emerald-300 border-emerald-500/30',
          accentLine: 'bg-emerald-500',
          container: `border-emerald-600 ${activeRing}`,
        };
      case 'dma':
        return {
          bg: 'bg-cyan-950/90 hover:bg-cyan-900/80',
          border: 'border-cyan-500/60',
          text: 'text-cyan-300',
          badge: 'bg-cyan-500/20 text-cyan-300 border-cyan-500/30',
          accentLine: 'bg-cyan-500',
          container: `border-cyan-600 ${activeRing}`,
        };
      case 'sync':
        return {
          bg: 'bg-purple-950/90 hover:bg-purple-900/80',
          border: 'border-purple-500/60',
          text: 'text-purple-300',
          badge: 'bg-purple-500/20 text-purple-300 border-purple-500/30',
          accentLine: 'bg-purple-500',
          container: `border-purple-600 ${activeRing}`,
        };
      case 'compute':
        return {
          bg: 'bg-amber-950/90 hover:bg-amber-900/80',
          border: 'border-amber-500/60',
          text: 'text-amber-300',
          badge: 'bg-amber-500/20 text-amber-300 border-amber-500/30',
          accentLine: 'bg-amber-500',
          container: `border-amber-600 ${activeRing}`,
        };
      case 'meta':
        return {
          bg: 'bg-rose-950/95 hover:bg-rose-900/95',
          border: 'border-rose-500/60',
          text: 'text-rose-300',
          badge: 'bg-rose-500/20 text-rose-300 border-rose-500/30',
          accentLine: 'bg-rose-500',
          container: `border-rose-600 ${activeRing}`,
        };
    }
  };

  // Drag and drop block sorting handlers
  const handleDragStart = (e: React.DragEvent, index: number) => {
    setDraggedIndex(index);
    e.dataTransfer.setData('action', 'reorder');
    e.dataTransfer.setData('index', index.toString());
  };

  const handleDragOver = (e: React.DragEvent, index: number) => {
    e.preventDefault();
  };

  const handleDrop = (e: React.DragEvent, destIndex: number) => {
    e.preventDefault();
    const action = e.dataTransfer.getData('action');
    
    if (action === 'reorder') {
      const srcIndex = parseInt(e.dataTransfer.getData('index'), 10);
      if (srcIndex !== destIndex) {
        onReorderBlocks(srcIndex, destIndex);
      }
    } else {
      // It's a new block dropped from the toolbox
      try {
        const rawData = e.dataTransfer.getData('text/plain');
        if (rawData) {
          const template = JSON.parse(rawData);
          onAddBlockAt(template, destIndex);
        }
      } catch (err) {
        console.error("Failed to drop new block", err);
      }
    }
    setDraggedIndex(null);
  };

  const handleDropOnEnd = (e: React.DragEvent) => {
    e.preventDefault();
    const action = e.dataTransfer.getData('action');
    if (action !== 'reorder') {
      try {
        const rawData = e.dataTransfer.getData('text/plain');
        if (rawData) {
          const template = JSON.parse(rawData);
          onAddBlockAt(template, blocks.length);
        }
      } catch (err) {
        console.error("Failed to drop on end", err);
      }
    }
  };

  return (
    <div className="flex flex-col h-full bg-slate-950 p-4 overflow-y-auto">
      <div className="flex items-center justify-between mb-4">
        <div>
          <h2 className="text-sm font-mono font-semibold text-slate-300 tracking-wider uppercase">Kernel Pipeline Stage</h2>
          <p className="text-xs text-slate-500 mt-0.5">Snap and sequence low-level JAX Pallas instructions.</p>
        </div>
        <div className="flex gap-2">
          {validationReport.isValid ? (
            <span className="inline-flex items-center gap-1 text-[11px] bg-emerald-500/15 border border-emerald-500/30 text-emerald-400 px-2 py-0.5 rounded-full font-mono">
              Compilation: PASS
            </span>
          ) : (
            <span className="inline-flex items-center gap-1 text-[11px] bg-rose-500/15 border border-rose-500/30 text-rose-400 px-2 py-0.5 rounded-full font-mono animate-pulse">
              Compilation: {validationReport.errors.length} ERRORS
            </span>
          )}
        </div>
      </div>

      {blocks.length === 0 ? (
        <div 
          onDragOver={(e) => e.preventDefault()}
          onDrop={handleDropOnEnd}
          className="flex-1 flex flex-col items-center justify-center border-2 border-dashed border-slate-800 rounded-xl p-8 text-center text-slate-500 space-y-3 min-h-[300px]"
        >
          <div className="w-12 h-12 rounded-full bg-slate-900 border border-slate-800 flex items-center justify-center">
            <Plus className="w-6 h-6 text-slate-600" />
          </div>
          <div>
            <p className="text-xs font-medium text-slate-400">Your kernel execution pipeline is empty</p>
            <p className="text-[11px] text-slate-600 mt-1 max-w-[280px] mx-auto">
              Drag primitives from the left toolbox or load a preset kernel template above to start compiling.
            </p>
          </div>
        </div>
      ) : (
        <div className="space-y-4 pb-12">
          {blocks.map((block, index) => {
            const isActive = activeStepIndex === index;
            const theme = getCategoryTheme(block.category, isActive);
            
            // Extract compiler messages specifically for this block
            const blockErrors = validationReport.errors.filter(e => e.blockId === block.id);
            const blockWarnings = validationReport.warnings.filter(w => w.blockId === block.id);

            return (
              <div
                key={block.id}
                draggable
                onDragStart={(e) => handleDragStart(e, index)}
                onDragOver={(e) => handleDragOver(e, index)}
                onDrop={(e) => handleDrop(e, index)}
                className="relative group select-none transition-all"
              >
                {/* Visual Scratch-style puzzle notch (indent top) */}
                <div className="absolute top-0 left-12 w-8 h-2.5 bg-slate-950 rounded-b-md border-x border-b border-slate-800 z-10"></div>

                {/* Main block frame */}
                <div className={`pt-4 pb-3.5 px-4 rounded-xl border-l-4 bg-slate-900/90 shadow-lg ${theme.border} ${theme.accentLine} ${theme.container}`}>
                  
                  {/* Top drag & info row */}
                  <div className="flex items-center justify-between gap-3 mb-3 border-b border-slate-800 pb-2">
                    <div className="flex items-center gap-2">
                      <div className="cursor-grab active:cursor-grabbing text-slate-600 hover:text-slate-400 shrink-0">
                        <Move className="w-4 h-4" />
                      </div>
                      <span className="text-[10px] font-mono text-slate-500">#{index + 1}</span>
                      <span className={`px-2 py-0.5 text-[9px] font-mono font-bold border rounded uppercase tracking-wider ${theme.badge}`}>
                        {block.category}
                      </span>
                      <span className="text-xs font-mono font-semibold text-slate-200">
                        {block.name}
                      </span>
                    </div>

                    {/* Block Action Controls */}
                    <div className="flex items-center gap-1 shrink-0 opacity-40 group-hover:opacity-100 transition-opacity">
                      <button
                        onClick={() => index > 0 && onReorderBlocks(index, index - 1)}
                        disabled={index === 0}
                        className="p-1 rounded text-slate-400 hover:text-white hover:bg-slate-800 disabled:opacity-20"
                        title="Move Up"
                      >
                        <ArrowUp className="w-3.5 h-3.5" />
                      </button>
                      <button
                        onClick={() => index < blocks.length - 1 && onReorderBlocks(index, index + 1)}
                        disabled={index === blocks.length - 1}
                        className="p-1 rounded text-slate-400 hover:text-white hover:bg-slate-800 disabled:opacity-20"
                        title="Move Down"
                      >
                        <ArrowDown className="w-3.5 h-3.5" />
                      </button>
                      <button
                        onClick={() => onRemoveBlock(block.id)}
                        className="p-1 rounded text-slate-500 hover:text-rose-400 hover:bg-rose-950/20"
                        title="Delete block"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>

                  {/* Inline Parameter Editing Forms */}
                  <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-2.5 bg-slate-950/50 p-2.5 rounded-lg border border-slate-800/80">
                    {/* Render parameters depending on block type */}
                    
                    {/* Pallas Call */}
                    {block.type === 'pallas_call' && (
                      <>
                        <div>
                          <label className="block text-[10px] font-mono text-slate-500 mb-1">kernel_name</label>
                          <input
                            type="text"
                            value={block.params.kernelName || ''}
                            onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, kernelName: e.target.value })}
                            className="w-full bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-2 py-1 font-mono focus:border-rose-500 focus:outline-none"
                          />
                        </div>
                        <div>
                          <label className="block text-[10px] font-mono text-slate-500 mb-1">grid_shape</label>
                          <input
                            type="text"
                            value={block.params.grid || ''}
                            onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, grid: e.target.value })}
                            className="w-full bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-2 py-1 font-mono focus:border-rose-500 focus:outline-none"
                          />
                        </div>
                        <div>
                          <label className="block text-[10px] font-mono text-slate-500 mb-1">inputs / outputs</label>
                          <div className="flex gap-1">
                            <input
                              type="text"
                              value={block.params.in_tensors || ''}
                              placeholder="Inputs"
                              onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, in_tensors: e.target.value })}
                              className="w-1/2 bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-2 py-1 font-mono focus:border-rose-500 focus:outline-none"
                            />
                            <input
                              type="text"
                              value={block.params.out_tensors || ''}
                              placeholder="Outputs"
                              onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, out_tensors: e.target.value })}
                              className="w-1/2 bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-2 py-1 font-mono focus:border-rose-500 focus:outline-none"
                            />
                          </div>
                        </div>
                      </>
                    )}

                    {/* HBM Reference */}
                    {block.type === 'hbm_ref' && (
                      <>
                        <div>
                          <label className="block text-[10px] font-mono text-slate-500 mb-1">tensor_name</label>
                          <input
                            type="text"
                            value={block.params.name || ''}
                            onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, name: e.target.value })}
                            className="w-full bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-2 py-1 font-mono focus:border-emerald-500 focus:outline-none"
                          />
                        </div>
                        <div>
                          <label className="block text-[10px] font-mono text-slate-500 mb-1">shape</label>
                          <input
                            type="text"
                            value={block.params.shape || ''}
                            onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, shape: e.target.value })}
                            className="w-full bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-2 py-1 font-mono focus:border-emerald-500 focus:outline-none"
                          />
                        </div>
                        <div className="flex items-center gap-4 h-full pt-4 pl-1">
                          <label className="inline-flex items-center cursor-pointer">
                            <input
                              type="checkbox"
                              checked={block.params.isOutput || false}
                              onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, isOutput: e.target.checked })}
                              className="sr-only peer"
                            />
                            <div className="relative w-8 h-4 bg-slate-800 peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full rtl:peer-checked:after:-translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-slate-400 after:border-slate-300 after:border after:rounded-full after:h-3 after:w-3 after:transition-all peer-checked:bg-emerald-600 peer-checked:after:bg-white"></div>
                            <span className="ms-2 text-[10px] font-mono text-slate-400">Is Output</span>
                          </label>
                        </div>
                      </>
                    )}

                    {/* VMEM Alloc */}
                    {block.type === 'vmem_alloc' && (
                      <>
                        <div>
                          <label className="block text-[10px] font-mono text-slate-500 mb-1">vmem_name</label>
                          <input
                            type="text"
                            value={block.params.name || ''}
                            onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, name: e.target.value })}
                            className="w-full bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-2 py-1 font-mono focus:border-emerald-500 focus:outline-none"
                          />
                        </div>
                        <div>
                          <label className="block text-[10px] font-mono text-slate-500 mb-1">tile_shape</label>
                          <input
                            type="text"
                            value={block.params.shape || ''}
                            onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, shape: e.target.value })}
                            className="w-full bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-2 py-1 font-mono focus:border-emerald-500 focus:outline-none"
                          />
                        </div>
                        <div>
                          <label className="block text-[10px] font-mono text-slate-500 mb-1">dtype</label>
                          <select
                            value={block.params.dtype || 'float32'}
                            onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, dtype: e.target.value })}
                            className="w-full bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-1.5 py-1 font-mono focus:border-emerald-500 focus:outline-none"
                          >
                            <option value="float32">float32 (FP32)</option>
                            <option value="bfloat16">bfloat16 (BF16)</option>
                            <option value="int32">int32 (INT32)</option>
                            <option value="int8">int8 (INT8)</option>
                          </select>
                        </div>
                      </>
                    )}

                    {/* SMEM Alloc */}
                    {block.type === 'smem_alloc' && (
                      <>
                        <div>
                          <label className="block text-[10px] font-mono text-slate-500 mb-1">smem_name</label>
                          <input
                            type="text"
                            value={block.params.name || ''}
                            onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, name: e.target.value })}
                            className="w-full bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-2 py-1 font-mono focus:border-emerald-500 focus:outline-none"
                          />
                        </div>
                        <div>
                          <label className="block text-[10px] font-mono text-slate-500 mb-1">initial_value</label>
                          <input
                            type="text"
                            value={block.params.value || ''}
                            onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, value: e.target.value })}
                            className="w-full bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-2 py-1 font-mono focus:border-emerald-500 focus:outline-none"
                          />
                        </div>
                        <div>
                          <label className="block text-[10px] font-mono text-slate-500 mb-1">dtype</label>
                          <select
                            value={block.params.dtype || 'int32'}
                            onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, dtype: e.target.value })}
                            className="w-full bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-1.5 py-1 font-mono focus:border-emerald-500 focus:outline-none"
                          >
                            <option value="int32">int32</option>
                            <option value="int8">int8</option>
                            <option value="float32">float32</option>
                          </select>
                        </div>
                      </>
                    )}

                    {/* BlockSpec */}
                    {block.type === 'block_spec' && (
                      <>
                        <div>
                          <label className="block text-[10px] font-mono text-slate-500 mb-1">target_tensor</label>
                          <input
                            type="text"
                            value={block.params.tensorName || ''}
                            onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, tensorName: e.target.value })}
                            className="w-full bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-2 py-1 font-mono focus:border-emerald-500 focus:outline-none"
                          />
                        </div>
                        <div>
                          <label className="block text-[10px] font-mono text-slate-500 mb-1">block_shape</label>
                          <input
                            type="text"
                            value={block.params.block_shape || ''}
                            onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, block_shape: e.target.value })}
                            className="w-full bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-2 py-1 font-mono focus:border-emerald-500 focus:outline-none"
                          />
                        </div>
                        <div>
                          <label className="block text-[10px] font-mono text-slate-500 mb-1">index_map</label>
                          <input
                            type="text"
                            value={block.params.index_map || ''}
                            onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, index_map: e.target.value })}
                            className="w-full bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-2 py-1 font-mono focus:border-emerald-500 focus:outline-none"
                          />
                        </div>
                      </>
                    )}

                    {/* DMA Start */}
                    {block.type === 'dma_start' && (
                      <>
                        <div>
                          <label className="block text-[10px] font-mono text-slate-500 mb-1">dma_token</label>
                          <input
                            type="text"
                            value={block.params.token || ''}
                            onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, token: e.target.value })}
                            className="w-full bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-2 py-1 font-mono focus:border-cyan-500 focus:outline-none"
                          />
                        </div>
                        <div>
                          <label className="block text-[10px] font-mono text-slate-500 mb-1">source --&gt; dest</label>
                          <div className="flex gap-1 items-center">
                            <input
                              type="text"
                              value={block.params.src || ''}
                              placeholder="Src"
                              onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, src: e.target.value })}
                              className="w-1/2 bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-2 py-1 font-mono focus:border-cyan-500 focus:outline-none"
                            />
                            <span className="text-slate-600 text-xs">-&gt;</span>
                            <input
                              type="text"
                              value={block.params.dest || ''}
                              placeholder="Dest"
                              onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, dest: e.target.value })}
                              className="w-1/2 bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-2 py-1 font-mono focus:border-cyan-500 focus:outline-none"
                            />
                          </div>
                        </div>
                        <div>
                          <label className="block text-[10px] font-mono text-slate-500 mb-1">dma_direction</label>
                          <select
                            value={block.params.direction || 'HBM_TO_VMEM'}
                            onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, direction: e.target.value })}
                            className="w-full bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-1.5 py-1 font-mono focus:border-cyan-500 focus:outline-none"
                          >
                            <option value="HBM_TO_VMEM">HBM --&gt; VMEM</option>
                            <option value="VMEM_TO_HBM">VMEM --&gt; HBM</option>
                            <option value="HBM_TO_SMEM">HBM --&gt; SMEM (PROHIBITED)</option>
                          </select>
                        </div>
                      </>
                    )}

                    {/* DMA Wait */}
                    {block.type === 'dma_wait' && (
                      <div className="col-span-full">
                        <label className="block text-[10px] font-mono text-slate-500 mb-1">wait_for_token</label>
                        <input
                          type="text"
                          value={block.params.token || ''}
                          onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, token: e.target.value })}
                          className="w-full max-w-xs bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-2 py-1 font-mono focus:border-cyan-500 focus:outline-none"
                        />
                      </div>
                    )}

                    {/* Semaphore Init */}
                    {block.type === 'init_semaphore' && (
                      <>
                        <div className="col-span-2">
                          <label className="block text-[10px] font-mono text-slate-500 mb-1">semaphore_name</label>
                          <input
                            type="text"
                            value={block.params.name || ''}
                            onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, name: e.target.value })}
                            className="w-full bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-2 py-1 font-mono focus:border-purple-500 focus:outline-none"
                          />
                        </div>
                        <div>
                          <label className="block text-[10px] font-mono text-slate-500 mb-1">initial_value</label>
                          <input
                            type="number"
                            value={block.params.initial_value !== undefined ? block.params.initial_value : '1'}
                            onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, initial_value: parseInt(e.target.value, 10) || 0 })}
                            className="w-full bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-2 py-1 font-mono focus:border-purple-500 focus:outline-none"
                          />
                        </div>
                      </>
                    )}

                    {/* Semaphore Signal / Wait */}
                    {(block.type === 'semaphore_signal' || block.type === 'semaphore_wait') && (
                      <div className="col-span-full">
                        <label className="block text-[10px] font-mono text-slate-500 mb-1">semaphore_name</label>
                        <input
                          type="text"
                          value={block.params.name || ''}
                          onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, name: e.target.value })}
                          className="w-full max-w-xs bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-2 py-1 font-mono focus:border-purple-500 focus:outline-none"
                        />
                      </div>
                    )}

                    {/* MXU MatMul */}
                    {block.type === 'mxu_matmul' && (
                      <>
                        <div>
                          <label className="block text-[10px] font-mono text-slate-500 mb-1">lhs_vmem_tile (A)</label>
                          <input
                            type="text"
                            value={block.params.lhs || ''}
                            onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, lhs: e.target.value })}
                            className="w-full bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-2 py-1 font-mono focus:border-amber-500 focus:outline-none"
                          />
                        </div>
                        <div>
                          <label className="block text-[10px] font-mono text-slate-500 mb-1">rhs_vmem_tile (B)</label>
                          <input
                            type="text"
                            value={block.params.rhs || ''}
                            onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, rhs: e.target.value })}
                            className="w-full bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-2 py-1 font-mono focus:border-amber-500 focus:outline-none"
                          />
                        </div>
                        <div>
                          <label className="block text-[10px] font-mono text-slate-500 mb-1">accumulator (C)</label>
                          <input
                            type="text"
                            value={block.params.acc || ''}
                            onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, acc: e.target.value })}
                            className="w-full bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-2 py-1 font-mono focus:border-amber-500 focus:outline-none"
                          />
                        </div>
                      </>
                    )}

                    {/* Sparse Lookup */}
                    {block.type === 'sparse_lookup' && (
                      <>
                        <div>
                          <label className="block text-[10px] font-mono text-slate-500 mb-1">indices_vmem_tile</label>
                          <input
                            type="text"
                            value={block.params.indices || ''}
                            onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, indices: e.target.value })}
                            className="w-full bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-2 py-1 font-mono focus:border-amber-500 focus:outline-none"
                          />
                        </div>
                        <div>
                          <label className="block text-[10px] font-mono text-slate-500 mb-1">embedding_table_hbm</label>
                          <input
                            type="text"
                            value={block.params.table || ''}
                            onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, table: e.target.value })}
                            className="w-full bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-2 py-1 font-mono focus:border-amber-500 focus:outline-none"
                          />
                        </div>
                        <div>
                          <label className="block text-[10px] font-mono text-slate-500 mb-1">destination_vmem_tile</label>
                          <input
                            type="text"
                            value={block.params.dest || ''}
                            onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, dest: e.target.value })}
                            className="w-full bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-2 py-1 font-mono focus:border-amber-500 focus:outline-none"
                          />
                        </div>
                      </>
                    )}

                    {/* Vector Add */}
                    {block.type === 'vector_add' && (
                      <>
                        <div>
                          <label className="block text-[10px] font-mono text-slate-500 mb-1">operand_1 (VMEM)</label>
                          <input
                            type="text"
                            value={block.params.op1 || ''}
                            onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, op1: e.target.value })}
                            className="w-full bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-2 py-1 font-mono focus:border-amber-500 focus:outline-none"
                          />
                        </div>
                        <div>
                          <label className="block text-[10px] font-mono text-slate-500 mb-1">operand_2 (VMEM)</label>
                          <input
                            type="text"
                            value={block.params.op2 || ''}
                            onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, op2: e.target.value })}
                            className="w-full bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-2 py-1 font-mono focus:border-amber-500 focus:outline-none"
                          />
                        </div>
                        <div>
                          <label className="block text-[10px] font-mono text-slate-500 mb-1">destination (VMEM)</label>
                          <input
                            type="text"
                            value={block.params.dest || ''}
                            onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, dest: e.target.value })}
                            className="w-full bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-2 py-1 font-mono focus:border-amber-500 focus:outline-none"
                          />
                        </div>
                      </>
                    )}

                    {/* Vector ReLU */}
                    {block.type === 'vector_relu' && (
                      <>
                        <div className="col-span-2">
                          <label className="block text-[10px] font-mono text-slate-500 mb-1">source (VMEM)</label>
                          <input
                            type="text"
                            value={block.params.src || ''}
                            onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, src: e.target.value })}
                            className="w-full bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-2 py-1 font-mono focus:border-amber-500 focus:outline-none"
                          />
                        </div>
                        <div>
                          <label className="block text-[10px] font-mono text-slate-500 mb-1">destination (VMEM)</label>
                          <input
                            type="text"
                            value={block.params.dest || ''}
                            onChange={(e) => onUpdateBlockParams(block.id, { ...block.params, dest: e.target.value })}
                            className="w-full bg-slate-900 border border-slate-800 text-xs text-slate-200 rounded px-2 py-1 font-mono focus:border-amber-500 focus:outline-none"
                          />
                        </div>
                      </>
                    )}

                  </div>

                  {/* Inline Warning & Error Messages */}
                  {blockErrors.length > 0 && (
                    <div className="mt-2.5 p-2 bg-rose-950/40 border border-rose-500/20 text-rose-400 rounded-md text-[10px] font-mono flex items-start gap-1.5 leading-relaxed">
                      <AlertCircle className="w-3.5 h-3.5 shrink-0 text-rose-500 mt-0.5 animate-bounce" />
                      <div>
                        {blockErrors.map((err, i) => (
                          <div key={i}>{err.message}</div>
                        ))}
                      </div>
                    </div>
                  )}

                  {blockWarnings.length > 0 && (
                    <div className="mt-2.5 p-2 bg-amber-950/40 border border-amber-500/20 text-amber-300 rounded-md text-[10px] font-mono flex items-start gap-1.5 leading-relaxed">
                      <AlertTriangle className="w-3.5 h-3.5 shrink-0 text-amber-500 mt-0.5" />
                      <div>
                        {blockWarnings.map((warn, i) => (
                          <div key={i}>{warn.message}</div>
                        ))}
                      </div>
                    </div>
                  )}

                </div>

                {/* Bottom Notch extension bump matching block color */}
                <div className={`absolute -bottom-2 left-12 w-8 h-2.5 bg-slate-900 border-x border-b border-slate-800 z-20 rounded-b-md ${theme.accentLine}`}></div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
