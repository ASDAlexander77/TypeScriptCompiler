// a class object given to a kernel has fields of numbers: a string's is the CPU's pointer
class Named {
    name: string = "a";
    x: number = 0;
}

@kernel
function k(i: int, ns: Named[]) {
    ns[i].x = 1;
}

function main() {
    gpuLaunch(k, 1, [new Named()]);
}
