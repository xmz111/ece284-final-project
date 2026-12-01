`timescale 1ns/1ps
// Parameterized form of the synchronous-read behavioral SRAM used in HW7.
module sram #(parameter WIDTH=32,AW=11)(
 input clk,cen_n,wen_n,input [AW-1:0] addr,
 input [WIDTH-1:0] din,output [WIDTH-1:0] dout
);
 reg [WIDTH-1:0] memory[0:(1<<AW)-1];
 reg [AW-1:0] read_addr;
 assign dout=memory[read_addr];
 always @(posedge clk)begin
  if(!cen_n&&wen_n)read_addr<=addr;
  if(!cen_n&&!wen_n)memory[addr]<=din;
 end
endmodule
