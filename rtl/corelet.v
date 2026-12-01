`timescale 1ns/1ps
// FPGA boundary. Scratchpad SRAM instances are in core, outside this module.
module corelet #(parameter ROWS=8,COLS=8,BW=4,PW=24)(
 input clk,reset,
 input [ROWS*BW-1:0] xmem_q,
 input [COLS*PW-1:0] pmem_q,
 input l0_wr,l0_rd,weight_load,act_signed,ofifo_rd,
 input sfu_enable,input [2:0] sfu_op,input select_fifo,
 output [COLS*PW-1:0] result,
 output l0_ready,ofifo_valid,overflow
);
 wire [ROWS*BW-1:0] west;
 wire [ROWS-1:0] west_valid;
 wire [COLS*PW-1:0] south,fifo_out,sfu_out;
 wire [COLS-1:0] south_valid;
 wire l0_overflow,ofifo_overflow;
 l0 #(.ROWS(ROWS),.BW(BW)) input_fifo(.clk(clk),.reset(reset),.wr(l0_wr),
  .rd(l0_rd),.weight_mode(weight_load),.din(xmem_q),.dout(west),
  .valid(west_valid),.ready(l0_ready),.overflow(l0_overflow));
 mac_array #(.ROWS(ROWS),.COLS(COLS),.BW(BW),.PW(PW)) array(.clk(clk),
  .reset(reset),.load(weight_load&&l0_rd),.act_signed(act_signed),
  .in_w(west),.valid_w(west_valid&{ROWS{!weight_load}}),
  .out_s(south),.valid_s(south_valid));
 ofifo #(.COLS(COLS),.PW(PW)) output_fifo(.clk(clk),.reset(reset),
  .rd(ofifo_rd),.wr(south_valid),.din(south),.dout(fifo_out),
  .valid(ofifo_valid),.overflow(ofifo_overflow));
 sfu #(.COLS(COLS),.PW(PW)) processor(.clk(clk),.reset(reset),
  .enable(sfu_enable),.op(sfu_op),.din(pmem_q),.dout(sfu_out));
 assign result=select_fifo?fifo_out:sfu_out;
 assign overflow=l0_overflow|ofifo_overflow;
endmodule
