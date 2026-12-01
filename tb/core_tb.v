`timescale 1ns/1ps
// Completes the memory/L0/PE/OFIFO/SFU stages of the supplied core_tb template.
module core_tb;
 reg clk=0,reset=1,act_signed=0;
 reg [3:0] cmd=0;reg [11:0] addr=0;
 reg [2:0] sfu_op=0;reg [191:0] host_data=0;
 wire [191:0] read_data;wire ofifo_valid,l0_ready,overflow;
 reg [31:0] weights[0:131071],activations[0:131071];
 reg [191:0] expected[0:4095];
 integer cycles=0,xwrites=0,weight_loads=0,passes=0,errors=0,comparisons=0;
 integer n,ic,oc,kernels,relu_mode,ot,it,k,p,begin_cycle,end_cycle,dummy;
 integer trace_fd=0;
 reg [2047:0] case_dir,filename;
 core dut(.*);
 always #5 clk=~clk;
 always @(posedge clk)begin
  cycles<=cycles+1;
  if(!reset&&overflow)$fatal(1,"FIFO overflow");
  if(!reset&&cmd==1)xwrites<=xwrites+1;
  if(trace_fd)$fwrite(trace_fd,"%0d,%0d,%0d,%0d,%0d\n",cycles,cmd,addr,l0_ready,ofifo_valid);
 end
 `include "controller_tasks.vh"
 initial begin
  if($test$plusargs("TRACE"))begin
   $dumpfile("build/core_tb.vcd");$dumpvars(1,core_tb);
   trace_fd=$fopen("results/controller_trace.csv","w");
   $fwrite(trace_fd,"cycle,command,address,l0_ready,ofifo_valid\n");
  end
  if(!$value$plusargs("CASE=%s",case_dir))$fatal(1,"CASE required");
  if(!$value$plusargs("N=%d",n))n=16;
  if(!$value$plusargs("IC=%d",ic))ic=8;
  if(!$value$plusargs("OC=%d",oc))oc=8;
  if(!$value$plusargs("K=%d",kernels))kernels=9;
  if(!$value$plusargs("RELU=%d",relu_mode))relu_mode=1;
  filename={case_dir,"/weight.txt"};$readmemh(filename,weights,0,(oc/8)*(ic/8)*kernels*8-1);
  filename={case_dir,"/input.txt"};$readmemh(filename,activations,0,(ic/8)*kernels*n-1);
  filename={case_dir,"/psum.txt"};$readmemh(filename,expected,0,(oc/8)*n-1);
  reset_core();begin_cycle=cycles;
  for(p=0;p<n*(oc/8);p=p+1)step(9,p,0,0);
  for(ot=0;ot<oc/8;ot=ot+1)
   for(it=0;it<ic/8;it=it+1)
    for(k=0;k<kernels;k=k+1)begin
     load_weight(((ot*(ic/8)+it)*kernels+k)*8);
     run_pass((it*kernels+k)*n,ot*n,n,0);
    end
  if(relu_mode)for(p=0;p<n*(oc/8);p=p+1)begin
   step(6,p,1,0);step(6,p,4,0);idle(1);step(7,p,0,0);
  end
  end_cycle=cycles;
  compare_output(0,0,n*(oc/8));
  $display("RESULT errors=%0d comparisons=%0d cycles=%0d passes=%0d weight_loads=%0d xmem_writes=%0d",errors,comparisons,end_cycle-begin_cycle,passes,weight_loads,xwrites);
  if(errors)$fatal(1,"Convolution verification failed");
  if(trace_fd)$fclose(trace_fd);
  $finish;
 end
 initial begin #200000000;$fatal(1,"Timeout");end
endmodule
