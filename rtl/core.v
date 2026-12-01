`timescale 1ns/1ps
// Testbench-controlled scratchpad interface, extending the course core_tb flow.
// cmd: 0 idle; 1 host->X SRAM; 2 X SRAM->L0; 3 L0->weights;
// 4 L0->array; 5 OFIFO->P SRAM; 6 P SRAM->SFU; 7 SFU->P SRAM;
// 8 read P SRAM; 9 host->P SRAM (initialization only).
module core #(parameter ROWS=8,COLS=8,BW=4,PW=24)(
 input clk,reset,input [3:0] cmd,input [11:0] addr,
 input [COLS*PW-1:0] host_data,input [2:0] sfu_op,input act_signed,
 output [COLS*PW-1:0] read_data,output ofifo_valid,l0_ready,overflow
);
 wire [ROWS*BW-1:0] xq;
 wire [COLS*PW-1:0] pq,result;
 reg l0_wr_q,sfu_en_q;reg [2:0] sfu_op_q;
 wire pwrite=cmd==5||cmd==7||cmd==9;
 wire pread=cmd==6||cmd==8;
 sram #(.WIDTH(ROWS*BW)) xmem(.clk(clk),.cen_n(!(cmd==1||cmd==2)),
  .wen_n(cmd!=1),.addr(addr[10:0]),.din(host_data[ROWS*BW-1:0]),.dout(xq));
 sram #(.WIDTH(COLS*PW),.AW(12)) pmem(.clk(clk),.cen_n(!(pwrite||pread)),
  .wen_n(!pwrite),.addr(addr),.din(cmd==9?host_data:result),.dout(pq));
 assign read_data=pq;
 always @(posedge clk)begin
  if(reset)begin l0_wr_q<=0;sfu_en_q<=0;sfu_op_q<=0;end
  else begin l0_wr_q<=cmd==2;sfu_en_q<=cmd==6;sfu_op_q<=sfu_op;end
 end
 corelet #(.ROWS(ROWS),.COLS(COLS),.BW(BW),.PW(PW)) compute(.clk(clk),
  .reset(reset),.xmem_q(xq),.pmem_q(pq),.l0_wr(l0_wr_q),
  .l0_rd(cmd==3||cmd==4),.weight_load(cmd==3),.act_signed(act_signed),
  .ofifo_rd(cmd==5),.sfu_enable(sfu_en_q),.sfu_op(sfu_op_q),
  .select_fifo(cmd==5),.result(result),.l0_ready(l0_ready),
  .ofifo_valid(ofifo_valid),.overflow(overflow));
endmodule
