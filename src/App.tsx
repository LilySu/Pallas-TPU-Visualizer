import React, { useState, useEffect, useRef } from 'react';
import { Block, HardwareState, ValidationReport } from './types';
import { PRESET_KERNELS, BLOCK_TEMPLATES } from './data/pallasTemplates';
import { generatePallasCode } from './utils/codeGen';
import BlockToolbox from './components/BlockToolbox';
import BlockWorkspace from './components/BlockWorkspace';
import HardwareVisualizer from './components/HardwareVisualizer';
import GeneratedCodePanel from './components/GeneratedCodePanel';
import SpecsReference from './components/SpecsReference';

import { 
  Cpu, 
  Play, 
  Pause, 
  RotateCcw, 
  SkipForward, 
  BookOpen, 
  Layers, 
  Code2, 
  Activity, 
  Settings, 
  Info,
  HelpCircle,
  FolderOpen,
  Terminal,
  Clock
} from 'lucide-react';

export default function App() {
  // Preset select state
  const [selectedPresetId, setSelectedPresetId] = useState<string>(PRESET_KERNELS[0].id);
  
  // Pipeline blocks state - initialize with the GEMM matrix multiplication preset
  const [blocks, setBlocks] = useState<Block[]>(() => {
    // Clone preset blocks to avoid mutating reference
    return JSON.parse(JSON.stringify(PRESET_KERNELS[0].blocks));
  });

  // Editor states
  const [activeTab, setActiveTab] = useState<'visualizer' | 'code' | 'specs'>('visualizer');
  
  // Simulator states
  const [activeStepIndex, setActiveStepIndex] = useState<number | null>(null);
  const [isSimPlaying, setIsSimPlaying] = useState(false);
  const [simSpeed, setSimSpeed] = useState<number>(1000); // ms per step
  const [simLogs, setSimLogs] = useState<string[]>(['[Kernel Runtime] Hardware visualizer initialized. Load a preset and click Play.']);
  const simTimerRef = useRef<any>(null);

  // Validation report state
  const [validationReport, setValidationReport] = useState<ValidationReport>({
    isValid: true,
    errors: [],
    warnings: []
  });

  // Trigger compiler validation on block modifications
  useEffect(() => {
    const report = validatePallasKernel(blocks);
    setValidationReport(report);
  }, [blocks]);

  // Handle preset loading
  const handleLoadPreset = (presetId: string) => {
    const preset = PRESET_KERNELS.find(k => k.id === presetId);
    if (preset) {
      setBlocks(JSON.parse(JSON.stringify(preset.blocks)));
      setSelectedPresetId(presetId);
      handleResetSimulation();
      addLog(`[Compiler] Loaded preset kernel: ${preset.name}`);
    }
  };

  // Log message helper
  const addLog = (msg: string) => {
    const time = new Date().toLocaleTimeString();
    setSimLogs(prev => [`[${time}] ${msg}`, ...prev].slice(0, 50));
  };

  // BLOCK CRUD OPERATIONS
  const handleAddBlock = (template: Omit<Block, 'id'>) => {
    const newBlock: Block = {
      ...template,
      id: `${template.type}_${Date.now()}_${Math.floor(Math.random() * 1000)}`,
    };
    setBlocks(prev => [...prev, newBlock]);
    addLog(`[Editor] Added primitive: ${newBlock.name}`);
  };

  const handleAddBlockAt = (template: Omit<Block, 'id'>, index: number) => {
    const newBlock: Block = {
      ...template,
      id: `${template.type}_${Date.now()}_${Math.floor(Math.random() * 1000)}`,
    };
    setBlocks(prev => {
      const next = [...prev];
      next.splice(index, 0, newBlock);
      return next;
    });
    addLog(`[Editor] Inserted primitive ${newBlock.name} at position #${index + 1}`);
  };

  const handleUpdateBlockParams = (id: string, params: Record<string, any>) => {
    setBlocks(prev => prev.map(b => b.id === id ? { ...b, params } : b));
  };

  const handleRemoveBlock = (id: string) => {
    const target = blocks.find(b => b.id === id);
    setBlocks(prev => prev.filter(b => b.id !== id));
    if (target) {
      addLog(`[Editor] Removed primitive: ${target.name}`);
    }
  };

  const handleReorderBlocks = (fromIndex: number, toIndex: number) => {
    setBlocks(prev => {
      const next = [...prev];
      const [removed] = next.splice(fromIndex, 1);
      next.splice(toIndex, 0, removed);
      return next;
    });
  };

  const handleClearPipeline = () => {
    setBlocks([]);
    handleResetSimulation();
    addLog('[Editor] Pipeline cleared.');
  };

  // COMPILER VALIDATION LOGIC
  const validatePallasKernel = (blocksList: Block[]): ValidationReport => {
    const errors: Array<{ blockId: string; message: string }> = [];
    const warnings: Array<{ blockId: string; message: string }> = [];

    const hbmNames = new Set<string>();
    const vmemNames = new Set<string>();
    const smemNames = new Set<string>();
    const semaphoreNames = new Set<string>();

    // Gather global buffers first
    blocksList.forEach(b => {
      if (b.type === 'hbm_ref') {
        if (b.params.name) hbmNames.add(b.params.name);
      }
      if (b.type === 'vmem_alloc') {
        if (b.params.name) vmemNames.add(b.params.name);
      }
      if (b.type === 'smem_alloc') {
        if (b.params.name) smemNames.add(b.params.name);
      }
      if (b.type === 'init_semaphore') {
        if (b.params.name) semaphoreNames.add(b.params.name);
      }
    });

    // Detailed semantic and physical TPU checks
    blocksList.forEach((b, index) => {
      if (b.type === 'dma_start') {
        const { token, src, dest, direction } = b.params;

        if (!token) {
          errors.push({ blockId: b.id, message: "DMA start requires a valid, unique dma_token." });
        }

        if (direction === 'HBM_TO_SMEM') {
          errors.push({
            blockId: b.id,
            message: "Pallas Compilation Error: Direct DMA from HBM to SMEM is prohibited on Google Ironwood TPU. All external memory must pass through VMEM SRAM for vector staging."
          });
        }

        if (direction === 'HBM_TO_VMEM') {
          if (src && !hbmNames.has(src)) {
            errors.push({ blockId: b.id, message: `Buffer Reference Error: HBM source tensor '${src}' is not defined. Create an HBM Global Tensor block for it first.` });
          }
          if (dest && !vmemNames.has(dest)) {
            errors.push({ blockId: b.id, message: `Buffer Reference Error: Local destination buffer '${dest}' is not allocated in VMEM. Create an Alloc VMEM Buffer block first.` });
          }
        }

        if (direction === 'VMEM_TO_HBM') {
          if (src && !vmemNames.has(src)) {
            errors.push({ blockId: b.id, message: `Buffer Reference Error: Local source buffer '${src}' is not allocated in VMEM. Allocate it first.` });
          }
          if (dest && !hbmNames.has(dest)) {
            errors.push({ blockId: b.id, message: `Buffer Reference Error: Global HBM destination tensor '${dest}' is undefined. Declare it first.` });
          }
        }
      }

      if (b.type === 'dma_wait') {
        const { token } = b.params;
        if (!token) {
          errors.push({ blockId: b.id, message: "DMA wait requires a dma_token to release." });
        } else {
          let foundPriorStart = false;
          for (let i = 0; i < index; i++) {
            if (blocksList[i].type === 'dma_start' && blocksList[i].params.token === token) {
              foundPriorStart = true;
              break;
            }
          }
          if (!foundPriorStart) {
            errors.push({
              blockId: b.id,
              message: `Pallas Token Error: Async DMA wait token '${token}' has no matching prior dma_start block. This will cause an undefined hardware barrier crash.`
            });
          }
        }
      }

      if (b.type === 'semaphore_wait' || b.type === 'semaphore_signal') {
        const { name } = b.params;
        if (!name) {
          errors.push({ blockId: b.id, message: "Semaphore operation requires a semaphore name." });
        } else {
          let foundPriorInit = false;
          for (let i = 0; i < index; i++) {
            if (blocksList[i].type === 'init_semaphore' && blocksList[i].params.name === name) {
              foundPriorInit = true;
              break;
            }
          }
          if (!foundPriorInit) {
            errors.push({
              blockId: b.id,
              message: `Semaphore Reference Error: Semaphore '${name}' has not been initialized. Create an Init Semaphore block first.`
            });
          }
        }
      }

      if (b.type === 'mxu_matmul') {
        const { lhs, rhs, acc } = b.params;

        if (!lhs || !rhs || !acc) {
          errors.push({ blockId: b.id, message: "MatMul requires LHS, RHS, and accumulator (acc) VMEM block names." });
        } else {
          const lhsBlock = blocksList.find(x => x.type === 'vmem_alloc' && x.params.name === lhs);
          const rhsBlock = blocksList.find(x => x.type === 'vmem_alloc' && x.params.name === rhs);
          const accBlock = blocksList.find(x => x.type === 'vmem_alloc' && x.params.name === acc);

          if (!lhsBlock) {
            errors.push({ blockId: b.id, message: `Buffer Reference Error: LHS operand '${lhs}' is not allocated in local VMEM.` });
          }
          if (!rhsBlock) {
            errors.push({ blockId: b.id, message: `Buffer Reference Error: RHS operand '${rhs}' is not allocated in local VMEM.` });
          }
          if (!accBlock) {
            errors.push({ blockId: b.id, message: `Buffer Reference Error: Accumulator operand '${acc}' is not allocated in local VMEM.` });
          }

          // Systolic 256 alignment checks
          if (lhsBlock) {
            const dims = lhsBlock.params.shape.split(',').map((x: string) => parseInt(x.trim(), 10));
            if (dims.some((d: number) => d % 256 !== 0)) {
              warnings.push({
                blockId: b.id,
                message: `Hardware Alignment Warning: LHS '${lhs}' shape (${lhsBlock.params.shape}) is not divisible by 256. MXU systolic multiplier in TPU7x requires block shapes to be multiples of 256 for optimal hardware speed. Other dimensions will cause zero-padding compiler overhead.`
              });
            }
          }

          if (rhsBlock) {
            const dims = rhsBlock.params.shape.split(',').map((x: string) => parseInt(x.trim(), 10));
            if (dims.some((d: number) => d % 256 !== 0)) {
              warnings.push({
                blockId: b.id,
                message: `Hardware Alignment Warning: RHS '${rhs}' shape (${rhsBlock.params.shape}) is not divisible by 256. MXU systolic multiplier in TPU7x requires block shapes to be multiples of 256 for optimal hardware speed. Other dimensions will cause zero-padding compiler overhead.`
              });
            }
          }
        }
      }

      if (b.type === 'sparse_lookup') {
        const { indices, table, dest } = b.params;
        if (!indices || !table || !dest) {
          errors.push({ blockId: b.id, message: "Sparse lookup requires index tile, embedding table, and destination buffer names." });
        } else {
          if (!vmemNames.has(indices)) {
            errors.push({ blockId: b.id, message: `Buffer Reference Error: Index buffer '${indices}' is not allocated in local VMEM.` });
          }
          if (!hbmNames.has(table)) {
            errors.push({ blockId: b.id, message: `Buffer Reference Error: Global embedding table '${table}' is not declared in HBM.` });
          }
          if (!vmemNames.has(dest)) {
            errors.push({ blockId: b.id, message: `Buffer Reference Error: Local destination buffer '${dest}' is not allocated in VMEM.` });
          }
        }
      }

      if (b.type === 'vector_add') {
        const { op1, op2, dest } = b.params;
        if (!op1 || !op2 || !dest) {
          errors.push({ blockId: b.id, message: "Vector Add requires operand 1, operand 2, and destination buffer names." });
        } else {
          if (!vmemNames.has(op1)) {
            errors.push({ blockId: b.id, message: `Buffer Reference Error: Operand 1 '${op1}' is not allocated in VMEM.` });
          }
          if (!vmemNames.has(op2)) {
            errors.push({ blockId: b.id, message: `Buffer Reference Error: Operand 2 '${op2}' is not allocated in VMEM.` });
          }
          if (!vmemNames.has(dest)) {
            errors.push({ blockId: b.id, message: `Buffer Reference Error: Local destination buffer '${dest}' is not allocated in VMEM.` });
          }
        }
      }

      if (b.type === 'vector_relu') {
        const { src, dest } = b.params;
        if (!src || !dest) {
          errors.push({ blockId: b.id, message: "Vector ReLU requires source and destination buffer names." });
        } else {
          if (!vmemNames.has(src)) {
            errors.push({ blockId: b.id, message: `Buffer Reference Error: Source buffer '${src}' is not allocated in VMEM.` });
          }
          if (!vmemNames.has(dest)) {
            errors.push({ blockId: b.id, message: `Buffer Reference Error: Local destination buffer '${dest}' is not allocated in VMEM.` });
          }
        }
      }
    });

    return {
      isValid: errors.length === 0,
      errors,
      warnings
    };
  };

  // HARDWARE STATE STATISTICAL SIMULATOR
  const getHardwareStateAtStep = (stepIndex: number | null): HardwareState => {
    const hbmBuffers: any[] = [];
    const vmemBuffers: any[] = [];
    const smemBuffers: any[] = [];
    const semaphores: any[] = [];
    const activeDmaTransfers: any[] = [];
    let mxuStatus: 'idle' | 'active' = 'idle';
    let sparseCoreStatus: 'idle' | 'active' = 'idle';
    let activeDataPath: any = null;

    if (stepIndex === null) {
      return {
        hbmBuffers,
        vmemBuffers,
        smemBuffers,
        semaphores,
        activeDmaTransfers,
        activeStepIndex: null,
        isRunning: false,
        simulationSpeed: simSpeed,
        mxuStatus: 'idle',
        sparseCoreStatus: 'idle',
        activeDataPath: null
      };
    }

    // Construct hardware registers from 0 up to current selected step
    for (let i = 0; i <= stepIndex; i++) {
      const b = blocks[i];
      if (!b) continue;

      if (b.type === 'hbm_ref') {
        if (b.params.name && !hbmBuffers.some(x => x.name === b.params.name)) {
          hbmBuffers.push({
            name: b.params.name,
            shape: b.params.shape || '256, 256',
            dtype: b.params.dtype || 'float32',
            sizeBytes: 1024
          });
        }
      }

      if (b.type === 'vmem_alloc') {
        if (b.params.name && !vmemBuffers.some(x => x.name === b.params.name)) {
          vmemBuffers.push({
            name: b.params.name,
            shape: b.params.shape || '256, 256',
            dtype: b.params.dtype || 'float32',
            sizeBytes: 1024,
            status: 'empty'
          });
        }
      }

      if (b.type === 'smem_alloc') {
        if (b.params.name && !smemBuffers.some(x => x.name === b.params.name)) {
          smemBuffers.push({
            name: b.params.name,
            shape: 'scalar',
            dtype: b.params.dtype || 'int32',
            sizeBytes: 4,
            status: 'ready'
          });
        }
      }

      if (b.type === 'init_semaphore') {
        if (b.params.name && !semaphores.some(x => x.name === b.params.name)) {
          semaphores.push({
            name: b.params.name,
            value: b.params.initial_value !== undefined ? b.params.initial_value : 1
          });
        }
      }

      if (b.type === 'dma_start') {
        const { src, dest, direction, token } = b.params;
        if (direction === 'HBM_TO_VMEM') {
          const vmem = vmemBuffers.find(x => x.name === dest);
          if (vmem) vmem.status = 'loading';
        }

        if (i === stepIndex) {
          activeDmaTransfers.push({ id: token, src, dest, progress: 40 });
          activeDataPath = {
            from: direction === 'HBM_TO_VMEM' ? 'HBM' : 'VMEM',
            to: direction === 'HBM_TO_VMEM' ? 'VMEM' : 'HBM',
            label: `Asynchronous DMA Direct Access: ${src} --> ${dest}`
          };
        }
      }

      if (b.type === 'dma_wait') {
        const { token } = b.params;
        const priorDma = blocks.find((x, idx) => idx < i && x.type === 'dma_start' && x.params.token === token);
        if (priorDma) {
          const { dest, direction } = priorDma.params;
          if (direction === 'HBM_TO_VMEM') {
            const vmem = vmemBuffers.find(x => x.name === dest);
            if (vmem) vmem.status = 'ready';
          }
        }

        if (i === stepIndex) {
          activeDataPath = {
            from: 'VMEM',
            to: 'VMEM',
            label: `Hardware Memory Sync Barrier on DMA token '${token}' Completed`
          };
        }
      }

      if (b.type === 'semaphore_wait') {
        const { name } = b.params;
        const sem = semaphores.find(x => x.name === name);
        if (sem && sem.value > 0) {
          sem.value -= 1;
        }
        if (i === stepIndex) {
          activeDataPath = {
            from: 'SMEM',
            to: 'SMEM',
            label: `Hardware Semaphore '${name}' Decrement Wait (Barrier Guard Active)`
          };
        }
      }

      if (b.type === 'semaphore_signal') {
        const { name } = b.params;
        const sem = semaphores.find(x => x.name === name);
        if (sem) {
          sem.value += 1;
        }
        if (i === stepIndex) {
          activeDataPath = {
            from: 'SMEM',
            to: 'SMEM',
            label: `Hardware Semaphore '${name}' Incremented (Worker Signal Transmitted)`
          };
        }
      }

      if (b.type === 'mxu_matmul') {
        const { lhs, rhs, acc } = b.params;
        const v_lhs = vmemBuffers.find(x => x.name === lhs);
        const v_rhs = vmemBuffers.find(x => x.name === rhs);
        const v_acc = vmemBuffers.find(x => x.name === acc);
        if (v_lhs && v_lhs.status === 'empty') v_lhs.status = 'ready';
        if (v_rhs && v_rhs.status === 'empty') v_rhs.status = 'ready';
        if (v_acc) v_acc.status = 'ready';

        if (i === stepIndex) {
          mxuStatus = 'active';
          activeDataPath = {
            from: 'VMEM',
            to: 'MXU',
            label: `256x256 Systolic Matrix Multiplication: LHS (${lhs}) x RHS (${rhs}) accumulate to Accumulator (${acc})`
          };
        }
      }

      if (b.type === 'sparse_lookup') {
        const { indices, table, dest } = b.params;
        const v_idx = vmemBuffers.find(x => x.name === indices);
        const v_dest = vmemBuffers.find(x => x.name === dest);
        if (v_idx && v_idx.status === 'empty') v_idx.status = 'ready';
        if (v_dest) v_dest.status = 'ready';

        if (i === stepIndex) {
          sparseCoreStatus = 'active';
          activeDataPath = {
            from: 'HBM',
            to: 'SparseCore',
            label: `SparseCore Lookup Staging: tables ${table} indexed by tile ${indices}`
          };
        }
      }

      if (b.type === 'vector_add') {
        const { op1, op2, dest } = b.params;
        const v_op1 = vmemBuffers.find(x => x.name === op1);
        const v_op2 = vmemBuffers.find(x => x.name === op2);
        const v_dest = vmemBuffers.find(x => x.name === dest);
        if (v_op1 && v_op1.status === 'empty') v_op1.status = 'ready';
        if (v_op2 && v_op2.status === 'empty') v_op2.status = 'ready';
        if (v_dest) v_dest.status = 'ready';

        if (i === stepIndex) {
          mxuStatus = 'active';
          activeDataPath = {
            from: 'VMEM',
            to: 'MXU',
            label: `Vector ALU addition: operands ${op1} and ${op2} saved to ${dest}`
          };
        }
      }

      if (b.type === 'vector_relu') {
        const { src, dest } = b.params;
        const v_src = vmemBuffers.find(x => x.name === src);
        const v_dest = vmemBuffers.find(x => x.name === dest);
        if (v_src && v_src.status === 'empty') v_src.status = 'ready';
        if (v_dest) v_dest.status = 'ready';

        if (i === stepIndex) {
          mxuStatus = 'active';
          activeDataPath = {
            from: 'VMEM',
            to: 'MXU',
            label: `Vector ALU ReLU activation: applying rectified limit on ${src} into ${dest}`
          };
        }
      }
    }

    return {
      hbmBuffers,
      vmemBuffers,
      smemBuffers,
      semaphores,
      activeDmaTransfers,
      activeStepIndex: stepIndex,
      isRunning: stepIndex !== null,
      simulationSpeed: simSpeed,
      mxuStatus,
      sparseCoreStatus,
      activeDataPath
    };
  };

  const hardwareState = getHardwareStateAtStep(activeStepIndex);

  // SIMULATOR RUNNER TRIGGERING
  const handleStepForward = () => {
    if (blocks.length === 0) return;
    
    // Check if compilation is passing before letting the step execute
    if (!validationReport.isValid) {
      addLog("[Runtime Error] Cannot simulate. The kernel has compilation errors! Resolve them in the block stage first.");
      setIsSimPlaying(false);
      return;
    }

    setActiveStepIndex(prev => {
      if (prev === null) {
        const nextIdx = 0;
        logExecutionBlock(blocks[nextIdx], nextIdx);
        return nextIdx;
      }
      if (prev >= blocks.length - 1) {
        addLog("[Runtime] Kernel execution completed successfully.");
        setIsSimPlaying(false);
        return null; // wrap around / reset
      }
      const nextIdx = prev + 1;
      logExecutionBlock(blocks[nextIdx], nextIdx);
      return nextIdx;
    });
  };

  const logExecutionBlock = (b: Block, index: number) => {
    if (!b) return;
    let detail = '';
    
    if (b.type === 'pallas_call') {
      detail = `[Compiler] Launcher initialization. Grid dimensions: (${b.params.grid}), name: ${b.params.kernelName}`;
    } else if (b.type === 'hbm_ref') {
      detail = `[HBM Allocation] Declared external buffer '${b.params.name}' of shape (${b.params.shape}) in off-chip memory.`;
    } else if (b.type === 'vmem_alloc') {
      detail = `[SRAM Allocation] Allocated ${b.params.shape} high-speed Vector SRAM tile workspace named '${b.params.name}'.`;
    } else if (b.type === 'dma_start') {
      detail = `[DMA Engine] Dispatching async DMA descriptor. Loading ${b.params.src} to local ${b.params.dest}. token: ${b.params.token}`;
    } else if (b.type === 'dma_wait') {
      detail = `[Sync Engine] Hardware thread sleep barrier activated. Pausing TPU execution until DMA token '${b.params.token}' completes transfers.`;
    } else if (b.type === 'mxu_matmul') {
      detail = `[Systolic MXU Core] Activating 256x256 Tensor Core matrix multiply unit on VMEM frames '${b.params.lhs}' & '${b.params.rhs}'.`;
    } else if (b.type === 'sparse_lookup') {
      detail = `[SparseCore Subsystem] Initiated asynchronous gathering. Running sparse lookup table indexing.`;
    } else if (b.type === 'vector_add') {
      detail = `[Vector ALU] Dispatching parallel vector ALU addition thread. dest: ${b.params.dest}`;
    } else if (b.type === 'vector_relu') {
      detail = `[Vector ALU] Applying elementwise ReLU activation threshold. dest: ${b.params.dest}`;
    } else if (b.type === 'init_semaphore') {
      detail = `[Scalar Registers] Initialized hardware semaphore '${b.params.name}' to initial value of ${b.params.initial_value}.`;
    } else if (b.type === 'semaphore_wait') {
      detail = `[Scalar Core] semaphore_wait invoked. Pausing instruction thread if semaphore '${b.params.name}' is zero.`;
    } else if (b.type === 'semaphore_signal') {
      detail = `[Scalar Core] semaphore_signal transmitted. Incremented semaphore '${b.params.name}'.`;
    }

    addLog(`[Step #${index + 1}] ${detail}`);
  };

  const handleResetSimulation = () => {
    setActiveStepIndex(null);
    setIsSimPlaying(false);
    if (simTimerRef.current) {
      clearInterval(simTimerRef.current);
      simTimerRef.current = null;
    }
    setSimLogs(['[Kernel Runtime] Hardware simulator reset. Ready to execute.']);
  };

  // Autoplay handler
  useEffect(() => {
    if (isSimPlaying) {
      simTimerRef.current = setInterval(() => {
        handleStepForward();
      }, simSpeed);
    } else {
      if (simTimerRef.current) {
        clearInterval(simTimerRef.current);
        simTimerRef.current = null;
      }
    }
    return () => {
      if (simTimerRef.current) clearInterval(simTimerRef.current);
    };
  }, [isSimPlaying, simSpeed, blocks, validationReport]);

  const pythonCode = generatePallasCode(blocks);

  return (
    <div className="flex flex-col h-screen w-screen bg-slate-950 text-slate-100 overflow-hidden font-sans">
      
      {/* 1. APP HEADER */}
      <header className="flex items-center justify-between px-5 py-3.5 bg-slate-900 border-b border-slate-800 shrink-0 shadow-lg relative z-50">
        <div className="flex items-center gap-3">
          {/* Custom SVG logo showing a glowing TPU grid */}
          <div className="relative flex items-center justify-center w-9 h-9 rounded-lg bg-emerald-950 border border-emerald-500 shadow-lg shadow-emerald-500/20">
            <Cpu className="w-5 h-5 text-emerald-400" />
            <div className="absolute inset-0 bg-emerald-400/10 rounded-lg animate-pulse"></div>
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-sm font-mono font-bold tracking-tight text-slate-100">PALLAS TPU KERNEL VISUALIZER</h1>
              <span className="text-[10px] bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 px-2 py-0.5 rounded-full font-mono font-bold uppercase tracking-wider">
                Ironwood TPU7x
              </span>
            </div>
            <p className="text-[11px] text-slate-400 mt-0.5">Custom Scratch-Style Block Programming & Compilation Stage</p>
          </div>
        </div>

        {/* Preset Selector */}
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-1.5 bg-slate-950 border border-slate-800 px-3 py-1.5 rounded-lg">
            <FolderOpen className="w-3.5 h-3.5 text-slate-400 shrink-0" />
            <label className="text-[10px] font-mono font-semibold text-slate-500 uppercase">Preset Core:</label>
            <select
              value={selectedPresetId}
              onChange={(e) => handleLoadPreset(e.target.value)}
              className="bg-transparent border-none text-xs font-mono font-bold text-slate-200 focus:outline-none cursor-pointer max-w-[240px] pr-2"
            >
              {PRESET_KERNELS.map(k => (
                <option key={k.id} value={k.id} className="bg-slate-900 text-slate-200">
                  [{k.tag}] {k.name}
                </option>
              ))}
            </select>
          </div>
          <button
            onClick={handleClearPipeline}
            className="px-3 py-1.5 text-xs font-medium rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 hover:text-white transition-colors"
          >
            Clear All
          </button>
        </div>
      </header>

      {/* 2. SUB-BAR: PLAYBACK & CONTROLS */}
      <section className="flex flex-wrap items-center justify-between px-5 py-2.5 bg-slate-950 border-b border-slate-900 shrink-0 relative z-40">
        {/* Playback Controls */}
        <div className="flex items-center gap-2">
          <button
            onClick={() => setIsSimPlaying(!isSimPlaying)}
            className={`flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold font-mono transition-all duration-200 border shadow-md ${
              isSimPlaying 
                ? 'bg-amber-600 border-amber-500 text-amber-50 hover:bg-amber-500 shadow-amber-950/20' 
                : 'bg-emerald-600 border-emerald-500 text-emerald-50 hover:bg-emerald-500 shadow-emerald-950/20'
            }`}
          >
            {isSimPlaying ? (
              <>
                <Pause className="w-3.5 h-3.5 shrink-0" />
                <span>PAUSE SIM</span>
              </>
            ) : (
              <>
                <Play className="w-3.5 h-3.5 shrink-0" />
                <span>PLAY KERNEL</span>
              </>
            )}
          </button>
          
          <button
            onClick={handleStepForward}
            className="flex items-center gap-1 px-3 py-1.5 text-xs font-medium bg-slate-900 hover:bg-slate-800 border border-slate-800 hover:border-slate-700 rounded-lg text-slate-200 transition-colors"
            title="Step Instruction Forward"
          >
            <SkipForward className="w-3.5 h-3.5" />
            <span>Step</span>
          </button>

          <button
            onClick={handleResetSimulation}
            className="p-1.5 text-slate-400 hover:text-slate-100 bg-slate-900 hover:bg-slate-800 border border-slate-800 hover:border-slate-700 rounded-lg transition-colors"
            title="Reset Hardware State"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>

          {/* Speed slider */}
          <div className="h-4 w-px bg-slate-850 mx-2"></div>
          
          <div className="flex items-center gap-2">
            <Clock className="w-3.5 h-3.5 text-slate-500" />
            <span className="text-[10px] font-mono text-slate-500 uppercase">Cycle Rate:</span>
            <input
              type="range"
              min="200"
              max="2000"
              step="100"
              value={simSpeed}
              onChange={(e) => setSimSpeed(parseInt(e.target.value, 10))}
              className="w-24 h-1 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-cyan-500"
            />
            <span className="text-[10px] font-mono text-slate-400 min-w-[50px]">
              {(simSpeed / 1000).toFixed(1)}s
            </span>
          </div>
        </div>

        {/* Live Step Badge */}
        <div className="flex items-center gap-2">
          {activeStepIndex !== null && (
            <div className="flex items-center gap-1.5 bg-slate-900 border border-slate-800 px-2.5 py-1 rounded-md">
              <span className="flex h-1.5 w-1.5 rounded-full bg-cyan-400 animate-pulse"></span>
              <span className="text-[10px] font-mono text-slate-300">
                ACTIVE INSTRUCTION: <span className="font-bold text-cyan-400">#{activeStepIndex + 1} / {blocks.length}</span>
              </span>
            </div>
          )}
        </div>
      </section>

      {/* 3. THREE COLUMN WORKSPACE */}
      <main className="flex-1 flex overflow-hidden min-h-0 relative">
        
        {/* LEFT COLUMN: BLOCKS PRIMITIVES TOOLBOX (Width: 1/4) */}
        <section className="w-full max-w-[280px] shrink-0 h-full border-r border-slate-900 relative z-10">
          <BlockToolbox onAddBlock={handleAddBlock} />
        </section>

        {/* MIDDLE COLUMN: ACTIVE DRAG-AND-DROP PIPELINE (Width: 2/5) */}
        <section className="flex-1 h-full border-r border-slate-900 flex flex-col min-w-0">
          <div className="flex-1 overflow-hidden min-h-0">
            <BlockWorkspace
              blocks={blocks}
              activeStepIndex={activeStepIndex}
              validationReport={validationReport}
              onUpdateBlockParams={handleUpdateBlockParams}
              onRemoveBlock={handleRemoveBlock}
              onReorderBlocks={handleReorderBlocks}
              onAddBlockAt={handleAddBlockAt}
            />
          </div>

          {/* LOWER PANEL: SIMULATOR EXECUTION CONSOLE LOGS */}
          <div className="h-[140px] border-t border-slate-900 bg-slate-950 flex flex-col shrink-0 overflow-hidden font-mono text-xs">
            <div className="bg-slate-900 border-b border-slate-850 px-3.5 py-1.5 flex items-center justify-between shrink-0">
              <div className="flex items-center gap-1.5 text-slate-400 uppercase text-[9px] tracking-wider font-bold">
                <Terminal className="w-3.5 h-3.5 text-emerald-400" />
                <span>TPU7x Kernel Assembly Debugger</span>
              </div>
              <button
                onClick={() => setSimLogs([])}
                className="text-[9px] text-slate-500 hover:text-slate-300"
              >
                Clear Console
              </button>
            </div>
            <div className="flex-1 overflow-y-auto p-3.5 space-y-1 bg-slate-950 select-text font-mono text-[11px] text-emerald-500/90 leading-relaxed scrollbar-thin scrollbar-thumb-slate-800">
              {simLogs.length === 0 ? (
                <div className="text-slate-600 text-center py-6">Console buffer empty. Execute pipeline instructions.</div>
              ) : (
                simLogs.map((log, i) => (
                  <div key={i} className="whitespace-pre-wrap font-mono">
                    {log}
                  </div>
                ))
              )}
            </div>
          </div>
        </section>

        {/* RIGHT COLUMN: MULTI-TAB DISPLAY PANEL (Width: 1/2) */}
        <section className="w-full max-w-[620px] shrink-0 h-full flex flex-col min-w-0 bg-slate-950">
          
          {/* Tabs header */}
          <div className="flex items-center bg-slate-900 border-b border-slate-800 px-3 shrink-0">
            <button
              onClick={() => setActiveTab('visualizer')}
              className={`flex items-center gap-1.5 px-4 py-3 text-xs font-mono font-bold uppercase border-b-2 transition-all ${
                activeTab === 'visualizer'
                  ? 'border-emerald-500 text-emerald-400 bg-slate-950/20'
                  : 'border-transparent text-slate-400 hover:text-slate-200'
              }`}
            >
              <Activity className="w-3.5 h-3.5" />
              <span>TPU7x Hardware Diagram</span>
            </button>
            <button
              onClick={() => setActiveTab('code')}
              className={`flex items-center gap-1.5 px-4 py-3 text-xs font-mono font-bold uppercase border-b-2 transition-all ${
                activeTab === 'code'
                  ? 'border-cyan-500 text-cyan-400 bg-slate-950/20'
                  : 'border-transparent text-slate-400 hover:text-slate-200'
              }`}
            >
              <Code2 className="w-3.5 h-3.5" />
              <span>JAX Python Code</span>
            </button>
            <button
              onClick={() => setActiveTab('specs')}
              className={`flex items-center gap-1.5 px-4 py-3 text-xs font-mono font-bold uppercase border-b-2 transition-all ${
                activeTab === 'specs'
                  ? 'border-purple-500 text-purple-400 bg-slate-950/20'
                  : 'border-transparent text-slate-400 hover:text-slate-200'
              }`}
            >
              <BookOpen className="w-3.5 h-3.5" />
              <span>TPU7x Arch Specs</span>
            </button>
          </div>

          {/* Active Tab viewport */}
          <div className="flex-1 min-h-0 overflow-hidden">
            {activeTab === 'visualizer' && <HardwareVisualizer state={hardwareState} />}
            {activeTab === 'code' && <GeneratedCodePanel codeString={pythonCode} />}
            {activeTab === 'specs' && <SpecsReference />}
          </div>

        </section>

      </main>
    </div>
  );
}
