`timescale 1ns/1ps
module mac #(parameter BW=4, PW=24)(
 input [BW-1:0] a,b,
 input act_signed,
 input signed [PW-1:0] c,
 output signed [PW-1:0] out
);
 wire signed [BW:0] ax=act_signed?{a[BW-1],a}:{1'b0,a};
 wire signed [BW-1:0] bx=b;
 wire signed [2*BW:0] product=ax*bx;
 assign out=c+product;
endmodule
