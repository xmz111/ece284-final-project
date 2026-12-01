`timescale 1ns/1ps
// 0 clear, 1 copy, 2 add, 3 shift current accumulator left four,
// 4 ReLU, 5 copy input shifted left four. All arithmetic is signed.
module sfu #(parameter COLS=8,PW=24)(
 input clk,reset,enable,input [2:0] op,
 input [COLS*PW-1:0] din,output [COLS*PW-1:0] dout
);
 reg signed [PW-1:0] acc[0:COLS-1];
 genvar c;
 generate for(c=0;c<COLS;c=c+1)begin:lane
  assign dout[c*PW+:PW]=acc[c];
  always @(posedge clk)begin
   if(reset)acc[c]<=0;
   else if(enable)case(op)
    0:acc[c]<=0;
    1:acc[c]<=$signed(din[c*PW+:PW]);
    2:acc[c]<=acc[c]+$signed(din[c*PW+:PW]);
    3:acc[c]<=acc[c]<<<4;
    4:if(acc[c]<0)acc[c]<=0;
    5:acc[c]<=$signed(din[c*PW+:PW])<<<4;
    default:acc[c]<=acc[c];
   endcase
  end
 end endgenerate
endmodule
