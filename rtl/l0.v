`timescale 1ns/1ps
// Eight FIFO banks. Weight reads are simultaneous; activation reads are skewed.
module l0 #(parameter ROWS=8, BW=4)(
 input clk,reset,wr,rd,weight_mode,
 input [ROWS*BW-1:0] din,
 output [ROWS*BW-1:0] dout,
 output [ROWS-1:0] valid,
 output ready,overflow
);
 wire [ROWS-1:0] full,empty,read_bank;
 reg [ROWS-1:0] delay_rd;
 assign ready=~|full;
 assign overflow=wr&&!ready;
 always @(posedge clk) begin
  if(reset||weight_mode)delay_rd<=0;
  else delay_rd<={delay_rd[ROWS-2:0],rd};
 end
 genvar r;
 generate for(r=0;r<ROWS;r=r+1)begin:bank
  if(r==0)assign read_bank[r]=rd;
  else assign read_bank[r]=weight_mode?rd:delay_rd[r-1];
  assign valid[r]=read_bank[r]&&!empty[r];
  fifo #(.WIDTH(BW)) f(.clk(clk),.reset(reset),.push(wr&&ready),
   .pop(read_bank[r]),.din(din[r*BW+:BW]),.dout(dout[r*BW+:BW]),
   .full(full[r]),.empty(empty[r]));
 end endgenerate
endmodule
