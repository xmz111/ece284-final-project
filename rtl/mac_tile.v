`timescale 1ns/1ps
module mac_tile #(parameter BW=4,PW=24)(
 input clk,reset,load,act_signed,valid_w,
 input [BW-1:0] in_w,
 input signed [PW-1:0] in_n,
 output [BW-1:0] out_e,
 output reg signed [PW-1:0] out_s,
 output reg valid_e
);
 reg [BW-1:0] weight,activation;
 wire signed [PW-1:0] sum;
 assign out_e=load?weight:activation;
 mac #(.BW(BW),.PW(PW)) m(.a(in_w),.b(weight),.act_signed(act_signed),.c(in_n),.out(sum));
 always @(posedge clk)begin
  if(reset)begin weight<=0;activation<=0;out_s<=0;valid_e<=0;end
  else if(load)begin weight<=in_w;valid_e<=0;end
  else begin
   valid_e<=valid_w;
   if(valid_w)begin activation<=in_w;out_s<=sum;end
  end
 end
endmodule
