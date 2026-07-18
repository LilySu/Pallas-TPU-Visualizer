import { Block } from '../types';

export function generatePallasCode(blocks: Block[]): string {
  const pallasCallBlock = blocks.find(b => b.type === 'pallas_call');
  const kernelName = pallasCallBlock?.params.kernelName || 'pallas_kernel';
  const gridShape = pallasCallBlock?.params.grid || '8, 8';
  const inTensors = pallasCallBlock?.params.in_tensors || 'A, B';
  const outTensors = pallasCallBlock?.params.out_tensors || 'C';

  const hbmRefs = blocks.filter(b => b.type === 'hbm_ref');
  const vmemAllocations = blocks.filter(b => b.type === 'vmem_alloc');
  const smemAllocations = blocks.filter(b => b.type === 'smem_alloc');
  const blockSpecs = blocks.filter(b => b.type === 'block_spec');
  const activeKernelSteps = blocks.filter(b => b.type !== 'pallas_call' && b.type !== 'hbm_ref' && b.type !== 'block_spec');

  let code = `"""
JAX Pallas TPU Custom Kernel
Compiled targeting Google Ironwood TPU (TPU7x)
Hardware details: 256x256 Systolic Matrix Execution Unit (MXU) and SparseCore.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

# --- Inner Core Kernel ---
def ${kernelName}_inner(\n`;

  // Inner kernel arguments are usually inputs followed by outputs in Pallas
  const args = [...hbmRefs.map(r => `${r.params.name}_ref`)];
  code += `    ${args.join(', ')}\n):\n`;
  code += `    # 1. Allocate Local SRAM Memory (VMEM/SMEM)\n`;

  if (vmemAllocations.length === 0 && smemAllocations.length === 0) {
    code += `    # [No VMEM/SMEM tiles allocated in pipeline]\n`;
  }

  // Generate VMEM allocations
  vmemAllocations.forEach(v => {
    code += `    ${v.params.name} = pl.alloc_vmem(shape=(${v.params.shape}), dtype=jnp.${v.params.dtype || 'float32'})\n`;
  });

  // Generate SMEM allocations
  smemAllocations.forEach(s => {
    code += `    ${s.params.name} = pl.alloc_smem(shape=(), dtype=jnp.${s.params.dtype || 'int32'}, initial_value=${s.params.value || '0'})\n`;
  });

  // Generate Semaphore initializations
  const semInits = blocks.filter(b => b.type === 'init_semaphore');
  if (semInits.length > 0) {
    code += `\n    # 2. Initialize Hardware-backed TPU Semaphores\n`;
    semInits.forEach(s => {
      code += `    ${s.params.name} = pl.Semaphore(initial_value=${s.params.initial_value !== undefined ? s.params.initial_value : '1'})\n`;
    });
  }

  code += `\n    # 3. Kernel Execution Pipeline\n`;
  
  if (activeKernelSteps.length === 0) {
    code += `    pass  # Add compute or DMA blocks to populate execution logic\n`;
  } else {
    activeKernelSteps.forEach(b => {
      if (b.type === 'init_semaphore') return; // Handled above

      if (b.type === 'dma_start') {
        const isHbmToVmem = b.params.direction === 'HBM_TO_VMEM';
        const srcRef = isHbmToVmem ? `${b.params.src}_ref` : b.params.src;
        const destRef = isHbmToVmem ? b.params.dest : `${b.params.dest}_ref`;
        code += `    ${b.params.token} = pl.dma_start(${srcRef}, ${destRef})\n`;
      } 
      else if (b.type === 'dma_wait') {
        code += `    pl.dma_wait(${b.params.token})\n`;
      } 
      else if (b.type === 'semaphore_wait') {
        code += `    pl.semaphore_wait(${b.params.name})\n`;
      } 
      else if (b.type === 'semaphore_signal') {
        code += `    pl.semaphore_signal(${b.params.name})\n`;
      } 
      else if (b.type === 'mxu_matmul') {
        code += `    # Call 256x256 Matrix Multiplier Systolic Array\n`;
        code += `    pl.mxu_matmul(${b.params.lhs}, ${b.params.rhs}, ${b.params.acc})\n`;
      } 
      else if (b.type === 'sparse_lookup') {
        code += `    # Accelerate embedding / sparse gather lookup using TPU SparseCore\n`;
        code += `    pl.sparse_core_lookup(indices=${b.params.indices}, table=${b.params.table}_ref, dest=${b.params.dest})\n`;
      } 
      else if (b.type === 'vector_add') {
        code += `    ${b.params.dest} = ${b.params.op1} + ${b.params.op2}\n`;
      } 
      else if (b.type === 'vector_relu') {
        code += `    ${b.params.dest} = jax.nn.relu(${b.params.src})\n`;
      }
    });
  }

  code += `\n# --- JAX Pallas Call Compilation & Orchestration ---\n`;
  code += `@jax.jit\n`;
  code += `def ${kernelName}_launcher(${inTensors}):\n`;
  code += `    # Compile and launch custom TPU kernel over ${gridShape} Grid\n`;
  code += `    return pl.pallas_call(\n`;
  code += `        ${kernelName}_inner,\n`;
  code += `        grid=(${gridShape}),\n`;
  
  // In Specs
  code += `        in_specs=[\n`;
  const inputs = hbmRefs.filter(r => !r.params.isOutput);
  inputs.forEach(r => {
    const spec = blockSpecs.find(s => s.params.tensorName === r.params.name);
    if (spec) {
      code += `            pl.BlockSpec(block_shape=(${spec.params.block_shape}), index_map=${spec.params.index_map}),  # for HBM tensor '${r.params.name}'\n`;
    } else {
      code += `            pl.BlockSpec(block_shape=(256, 256), index_map=lambda i, j: (i, j)),  # default for '${r.params.name}'\n`;
    }
  });
  code += `        ],\n`;

  // Out Specs
  code += `        out_specs=[\n`;
  const outputs = hbmRefs.filter(r => r.params.isOutput);
  outputs.forEach(r => {
    const spec = blockSpecs.find(s => s.params.tensorName === r.params.name);
    if (spec) {
      code += `            pl.BlockSpec(block_shape=(${spec.params.block_shape}), index_map=${spec.params.index_map}),  # for HBM output '${r.params.name}'\n`;
    } else {
      code += `            pl.BlockSpec(block_shape=(256, 256), index_map=lambda i, j: (i, j)),  # default for '${r.params.name}'\n`;
    }
  });
  code += `        ],\n`;
  code += `    )(${inTensors})\n`;

  return code;
}
