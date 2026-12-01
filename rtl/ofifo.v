`timescale 1ns/1ps
module ofifo #(parameter COLS=8,PW=24)(
 input clk,reset,rd,
 input [COLS-1:0] wr,
 input [COLS*PW-1:0] din,
 output [COLS*PW-1:0] dout,
 output valid,overflow
);
 wire [COLS-1:0] full,empty;
 assign valid=~|empty;
 assign overflow=|(full&wr);
 genvar c;
 generate for(c=0;c<COLS;c=c+1)begin:bank
  fifo #(.WIDTH(PW)) f(.clk(clk),.reset(reset),.push(wr[c]),.pop(rd&&valid),
   .din(din[c*PW+:PW]),.dout(dout[c*PW+:PW]),.full(full[c]),.empty(empty[c]));
 end endgenerate
endmodule
