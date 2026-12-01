`timescale 1ns/1ps
module video_tb;
 reg clk=0,reset=1,act_signed=0;
 reg [3:0] cmd=0;reg [11:0] addr=0;
 reg [2:0] sfu_op=0;reg [191:0] host_data=0;
 wire [191:0] read_data;wire ofifo_valid,l0_ready,overflow;
 reg [31:0] weights[0:4095],activations[0:131071];
 reg [191:0] expected[0:4095];
 integer cycles=0,xwrites=0,weight_loads=0,passes=0,errors=0,comparisons=0;
 integer n=256,kernels=9,mode,k,p,pass,frame,pass_count,begin_cycle,end_cycle;
 reg [2047:0] case_dir,filename;
 core dut(.*);
 always #5 clk=~clk;
 always @(posedge clk)begin
  cycles<=cycles+1;
  if(!reset&&overflow)$fatal(1,"FIFO overflow");
  if(!reset&&cmd==1)xwrites<=xwrites+1;
 end
 `include "controller_tasks.vh"
 initial begin
  if(!$value$plusargs("CASE=%s",case_dir))$fatal(1,"CASE required");
  filename={case_dir,"/weights.hex"};$readmemh(filename,weights,0,kernels*8-1);
  for(mode=0;mode<2;mode=mode+1)begin
   if(mode==0)filename={case_dir,"/expected_conventional.hex"};
   else filename={case_dir,"/expected_differential.hex"};
   $readmemh(filename,expected,0,4*n-1);
   if(mode==0)begin filename={case_dir,"/conventional.hex"};pass_count=8;end
   else begin filename={case_dir,"/differential.hex"};pass_count=5;end
   $readmemh(filename,activations,0,pass_count*kernels*n-1);
   reset_core();weight_loads=0;passes=0;xwrites=0;comparisons=0;begin_cycle=cycles;
   for(p=0;p<pass_count*n;p=p+1)step(9,p,0,0);
   for(k=0;k<kernels;k=k+1)begin
    load_weight(k*8);
    for(pass=0;pass<pass_count;pass=pass+1)
     run_pass((pass*kernels+k)*n,pass*n,n,mode==1&&pass>=2);
   end
   if(mode==0)begin
    for(frame=0;frame<4;frame=frame+1)
     for(p=0;p<n;p=p+1)begin
      step(6,(frame*2+1)*n+p,5,0);step(6,frame*2*n+p,2,0);
      idle(1);step(7,frame*2*n+p,0,0);
     end
   end else begin
    for(p=0;p<n;p=p+1)begin
     step(6,n+p,5,0);step(6,p,2,0);idle(1);step(7,p,0,0);
    end
    for(frame=1;frame<4;frame=frame+1)
     for(p=0;p<n;p=p+1)begin
      step(6,p,1,0);step(6,(frame+1)*n+p,2,0);
      idle(1);step(7,(frame+1)*n+p,0,0);
     end
   end
   end_cycle=cycles;
   for(frame=0;frame<4;frame=frame+1)begin
    if(mode==0)compare_output(frame*2*n,frame*n,n);
    else compare_output(frame==0?0:(frame+1)*n,frame*n,n);
   end
   $display("VIDEO mode=%0d errors=%0d output_values=%0d cycles=%0d passes_per_kernel=%0d matrix_passes=%0d weight_loads=%0d xmem_writes=%0d",mode,errors,comparisons,end_cycle-begin_cycle,pass_count,passes,weight_loads,xwrites);
  end
  if(errors)$fatal(1,"Video verification failed");
  $finish;
 end
 initial begin #200000000;$fatal(1,"Timeout");end
endmodule
