Algorithm 1   
Metropolis Monte Carlo  
1: for n \= 1, n ≤ nsteps do  
2: MC Move(ν → ν′) ▷ Propose an update to the system  
3: Compute ∆E \= E(ν′) − E(ν)  
4: if ∆E \< 0 then ▷ Accept if energy change is negative  
5:	 ν → ν′  
6: else if Rand()\< exp\[−β∆E\] then ▷ Accept if random number is small  
7: 	ν → ν′  
8: end if  
9: if mod(n, nsample) \= 0 then Compute Properties(ν)  
10: end if  
11: end for

Algorithm 2 
Spin flip Monte Carlo
1: for i = 1, i ≤ N do
2: 	x=Int[√N × Rand() + 1] ▷ Pick random x position
3: 	y=Int[√N × Rand() + 1] ▷ Pick random y position
4:	 s_old = sx,y
5: 	∆E = 2sx,y [J(sx+1,y + sx−1,y + sx,y+1 + sx,y−1) + h]
6: 	if ∆E < 0 then
7:		 sx,y = −sold ▷ Replace with flipped spin
8:	 else if Rand() ≤ exp[−β∆E] then
9:		 sx,y = −sold
10:	 end if
11: end for
