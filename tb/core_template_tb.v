// Derived from the core_tb.v supplied by prof. Mingu Kang, VVIP Lab, UCSD.
// Please do not spread the course code without permission.
// Completed Part 1 stages; the original instruction fields are retained below.
// Changes: 24-bit psums, explicit SFU operation, hex vector files, and readback
// of the stored final result. The untouched template is in reference/.
`timescale 1ns/1ps
module core_template_tb;
 parameter bw=4, psum_bw=24, col=8, row=8;
 reg clk=0, reset=1;
 wire [33:0] inst_q;
 reg [bw*row-1:0] D_xmem_q=0;
 reg CEN_xmem_q=1,WEN_xmem_q=1,CEN_pmem_q=1,WEN_pmem_q=1;
 reg [10:0] A_xmem_q=0,A_pmem_q=0;
 reg ofifo_rd_q=0,ififo_wr_q=0,ififo_rd_q=0;
 reg l0_rd_q=0,l0_wr_q=0,execute_q=0,load_q=0,acc_q=0;
 reg [2:0] sfu_op=0;
 wire ofifo_valid,overflow;
 wire [col*psum_bw-1:0] sfp_out;
 reg [31:0] weights[0:71],activations[0:287];
 reg [col*psum_bw-1:0] answer[0:31];
 reg [2047:0] case_dir,filename;
 integer n=16,kernels=9,relu_mode=1,kij,t,p,j,errors=0,comparisons=0;
 integer cycles=0,begin_cycle,end_cycle,trace_fd;
 integer stage_counts[0:8];
 assign inst_q[33]=acc_q;
 assign inst_q[32]=CEN_pmem_q;
 assign inst_q[31]=WEN_pmem_q;
 assign inst_q[30:20]=A_pmem_q;
 assign inst_q[19]=CEN_xmem_q;
 assign inst_q[18]=WEN_xmem_q;
 assign inst_q[17:7]=A_xmem_q;
 assign inst_q[6]=ofifo_rd_q;
 assign inst_q[5]=ififo_wr_q;
 assign inst_q[4]=ififo_rd_q;
 assign inst_q[3]=l0_rd_q;
 assign inst_q[2]=l0_wr_q;
 assign inst_q[1]=execute_q;
 assign inst_q[0]=load_q;
 core_template_adapter #(.bw(bw),.col(col),.row(row),.psum_bw(psum_bw))
  core_instance(.clk(clk),.reset(reset),.inst(inst_q),.D_xmem(D_xmem_q),
   .sfu_op(sfu_op),.ofifo_valid(ofifo_valid),.sfp_out(sfp_out),.overflow(overflow));
 always #5 clk=~clk;
 always @(posedge clk) begin
  cycles<=cycles+1;
  if(!reset&&overflow)$fatal(1,"Template FIFO overflow");
 end
 // Drive the original template controls on the falling edge. Each instruction
 // is sampled once on the next rising edge; SRAM/SFU latency is drained below.
 task step;
  input integer stage,address,operation;
  input [31:0] data;
  begin
   @(negedge clk);
   CEN_xmem_q=1;WEN_xmem_q=1;CEN_pmem_q=1;WEN_pmem_q=1;
   A_xmem_q=address;A_pmem_q=address;D_xmem_q=data;sfu_op=operation;
   ofifo_rd_q=0;l0_rd_q=0;l0_wr_q=0;execute_q=0;load_q=0;acc_q=0;
   case(stage)
    1:begin CEN_xmem_q=0;WEN_xmem_q=0;end
    2:begin CEN_xmem_q=0;l0_wr_q=1;end
    3:begin load_q=1;l0_rd_q=1;end
    4:begin execute_q=1;l0_rd_q=1;end
    5:begin CEN_pmem_q=0;WEN_pmem_q=0;ofifo_rd_q=1;end
    6:begin CEN_pmem_q=0;acc_q=1;end
    7:begin CEN_pmem_q=0;WEN_pmem_q=0;end
    8:begin CEN_pmem_q=0;end
   endcase
   @(posedge clk);#1;
   stage_counts[stage]=stage_counts[stage]+1;
   if(trace_fd)$fwrite(trace_fd,"%0d,%0d,%09h,%0d,%0d\n",cycles,stage,inst_q,address,operation);
  end
 endtask
 task idle;
  input integer count;
  integer d;
  begin for(d=0;d<count;d=d+1)step(0,0,0,0);end
 endtask
 initial begin
  trace_fd=0;
  for(j=0;j<9;j=j+1)stage_counts[j]=0;
  if(!$value$plusargs("CASE=%s",case_dir))$fatal(1,"CASE required");
  if(!$value$plusargs("N=%d",n))n=16;
  if(!$value$plusargs("K=%d",kernels))kernels=9;
  if(!$value$plusargs("RELU=%d",relu_mode))relu_mode=1;
  if(n<1||n>32||kernels!=9)$fatal(1,"Template entry supports one 8x8, 3x3 layer with N<=32");
  if($test$plusargs("TRACE"))begin
   trace_fd=$fopen("results/template_controller_trace.csv","w");
   $fwrite(trace_fd,"cycle,stage,instruction,address,sfu_operation\n");
  end
  filename={case_dir,"/weight.txt"};$readmemh(filename,weights,0,kernels*8-1);
  filename={case_dir,"/input.txt"};$readmemh(filename,activations,0,kernels*n-1);
  filename={case_dir,"/psum.txt"};$readmemh(filename,answer,0,n-1);
  idle(3);@(negedge clk);reset=0;idle(3);begin_cycle=cycles;
  for(kij=0;kij<kernels;kij=kij+1)begin
   /////// Activation and kernel data writing to L1 memory ///////
   for(t=0;t<n;t=t+1)step(1,t,0,activations[kij*n+t]);
   for(t=0;t<col;t=t+1)step(1,1024+t,0,weights[kij*8+7-t]);
   /////// Kernel data writing to L0 ///////
   for(t=0;t<col;t=t+1)step(2,1024+t,0,0);
   idle(2);
   /////// Kernel loading to PEs ///////
   for(t=0;t<col;t=t+1)step(3,0,0,0);
   idle(18);
   /////// Activation data writing to L0 ///////
   for(t=0;t<n;t=t+1)step(2,t,0,0);
   idle(2);
   /////// Execution ///////
   for(t=0;t<n;t=t+1)step(4,0,0,0);
   idle(20);
   /////// OFIFO READ and partial-sum SRAM write ///////
   for(t=0;t<n;t=t+1)begin
    if(!ofifo_valid)$fatal(1,"Template OFIFO empty at kernel %0d, position %0d",kij,t);
    step(5,1024+kij*n+t,0,0);
   end
   if(ofifo_valid)$fatal(1,"Template unexpected extra output");
  end
  /////// Accumulation across kernel positions and SRAM writeback ///////
  for(p=0;p<n;p=p+1)begin
   step(6,1024+p,1,0);
   for(kij=1;kij<kernels;kij=kij+1)step(6,1024+kij*n+p,2,0);
   idle(1);step(7,p,0,0);
  end
  /////// ReLU in SFU, followed by SRAM writeback ///////
  if(relu_mode)for(p=0;p<n;p=p+1)begin
   step(6,p,1,0);step(6,p,4,0);idle(1);step(7,p,0,0);
  end
  end_cycle=cycles;
  /////// Verification: read stored result through core ports ///////
  for(p=0;p<n;p=p+1)begin
   step(8,p,0,0);
   if(sfp_out!==answer[p])begin
    if(errors<5)$display("Template mismatch pos=%0d got=%048h expected=%048h",p,sfp_out,answer[p]);
    errors=errors+1;
   end
   comparisons=comparisons+col;
  end
  for(j=1;j<=7;j=j+1)if(stage_counts[j]==0)$fatal(1,"Missing template stage %0d",j);
  $display("TEMPLATE_RESULT errors=%0d comparisons=%0d cycles=%0d kernel_planes=%0d",errors,comparisons,end_cycle-begin_cycle,kernels);
  if(errors)$fatal(1,"Template verification failed");
  if(trace_fd)$fclose(trace_fd);
  $finish;
 end
 initial begin #200000000;$fatal(1,"Template timeout");end
endmodule
