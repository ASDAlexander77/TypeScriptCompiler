// a block's let and a catch variable of the module's code are no names after the block (#1924)
{ let q = 1; }
try { throw 1; } catch (e1) {}
print(typeof q, typeof e1);
