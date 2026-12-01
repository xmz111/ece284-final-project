`timescale 1ns/1ps
module fifo #(parameter WIDTH=4, DEPTH=64, AW=6)(
 input clk, reset, push, pop,
 input [WIDTH-1:0] din, output [WIDTH-1:0] dout,
 output full, empty
);
 reg [WIDTH-1:0] mem[0:DEPTH-1];
 reg [AW-1:0] rp,wp;
 reg [AW:0] count;
 wire take=pop&&!empty;
 wire put=push&&(!full||take);
 assign full=(count==DEPTH);
 assign empty=(count==0);
 assign dout=mem[rp];
 always @(posedge clk) begin
  if(reset) begin rp<=0;wp<=0;count<=0;end
  else begin
   if(put) begin mem[wp]<=din;wp<=wp+1'b1;end
   if(take) rp<=rp+1'b1;
   case({put,take})
    2'b10:count<=count+1'b1;
    2'b01:count<=count-1'b1;
    default:count<=count;
   endcase
  end
 end
endmodule
