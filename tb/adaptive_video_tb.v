`timescale 1ns/1ps
// Additional alpha controller. The required five-pass clipped-delta controller
// remains in video_tb.v; this entry falls back to full 8-bit frames when needed.
module adaptive_video_tb;
 reg clk=0,reset=1,act_signed=0;
 reg [3:0] cmd=0;reg [11:0] addr=0;
 reg [2:0] sfu_op=0;reg [191:0] host_data=0;
 wire [191:0] read_data;wire ofifo_valid,l0_ready,overflow;
 reg [31:0] weights[0:4095],activations[0:131071],control[0:12];
 reg [191:0] expected[0:4095];
 integer cycles=0,xwrites=0,weight_loads=0,passes=0,errors=0,comparisons=0;
 integer n=256,kernels=9,k,p,pass,frame,pass_count,base,is_delta,fallbacks;
 integer begin_cycle,end_cycle,next_base;
 reg [2047:0] case_dir,filename;
 core dut(.*);
 always #5 clk=~clk;
 always @(posedge clk)begin
  cycles<=cycles+1;
  if(!reset&&overflow)$fatal(1,"Adaptive FIFO overflow");
  if(!reset&&cmd==1)xwrites<=xwrites+1;
 end
 `include "controller_tasks.vh"
 initial begin
  if(!$value$plusargs("CASE=%s",case_dir))$fatal(1,"CASE required");
  filename={case_dir,"/weights.hex"};$readmemh(filename,weights,0,kernels*8-1);
  filename={case_dir,"/control.hex"};$readmemh(filename,control,0,12);
  pass_count=control[0];fallbacks=0;next_base=0;
  if(pass_count<5||pass_count>8)$fatal(1,"Invalid adaptive pass count");
  for(frame=0;frame<4;frame=frame+1)begin
   base=control[1+frame]>>1;is_delta=control[1+frame]&1;
   if(base!=next_base||base>=pass_count)$fatal(1,"Invalid frame pass map");
   if(frame==0&&is_delta)$fatal(1,"X0 must use unsigned nibble passes");
   if(control[5+base]!=is_delta)$fatal(1,"Activation mode does not match frame map");
   if(!is_delta)begin
    if(base+1>=pass_count||control[6+base]!=0)$fatal(1,"Missing unsigned high nibble");
    if(frame>0)fallbacks=fallbacks+1;
   end
   next_base=base+(is_delta?1:2);
  end
  if(next_base!=pass_count)$fatal(1,"Unexpected unused passes");
  filename={case_dir,"/adaptive.hex"};$readmemh(filename,activations,0,pass_count*kernels*n-1);
  // Full 8-bit golden, not the clipped-delta golden used by video_tb mode 1.
  filename={case_dir,"/expected_conventional.hex"};$readmemh(filename,expected,0,4*n-1);
  reset_core();begin_cycle=cycles;
  for(p=0;p<pass_count*n;p=p+1)step(9,p,0,0);
  for(k=0;k<kernels;k=k+1)begin
   load_weight(k*8);
   for(pass=0;pass<pass_count;pass=pass+1)
    run_pass((pass*kernels+k)*n,pass*n,n,control[5+pass]);
  end
  for(frame=0;frame<4;frame=frame+1)begin
   base=control[1+frame]>>1;is_delta=control[1+frame]&1;
   for(p=0;p<n;p=p+1)begin
    if(is_delta)begin
     step(6,p,1,0);step(6,base*n+p,2,0);
    end else begin
     step(6,(base+1)*n+p,5,0);step(6,base*n+p,2,0);
    end
    idle(1);step(7,base*n+p,0,0);
   end
  end
  end_cycle=cycles;
  for(frame=0;frame<4;frame=frame+1)compare_output((control[1+frame]>>1)*n,frame*n,n);
  $display("ADAPTIVE errors=%0d output_values=%0d cycles=%0d passes_per_kernel=%0d matrix_passes=%0d weight_loads=%0d fallback_frames=%0d xmem_writes=%0d",errors,comparisons,end_cycle-begin_cycle,pass_count,passes,weight_loads,fallbacks,xwrites);
  if(errors)$fatal(1,"Adaptive verification failed");
  $finish;
 end
 initial begin #200000000;$fatal(1,"Adaptive timeout");end
endmodule
