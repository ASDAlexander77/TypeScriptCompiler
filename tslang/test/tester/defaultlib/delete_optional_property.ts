// `delete` of an optional property leaves it undefined, as one never given: `in`, JSON.stringify and Object.keys leave
// it out (#2055). It was refused for a number or boolean property ("the operand of a 'delete' operator must be optional")
function main() {
    const cfg: { host: string; port?: number; on?: boolean; name?: string } = { host: "h", port: 80, on: true, name: "n" };
    assert("port" in cfg && cfg.port == 80, "given");
    delete cfg.port;
    delete cfg.on;
    assert(!("port" in cfg), "port deleted");
    assert(cfg.port === undefined && cfg.on === undefined, "undefined after delete");
    assert((cfg.port ?? 1) == 1, "?? after delete");
    assert(JSON.stringify(cfg) == '{"host":"h","name":"n"}', "JSON leaves deleted out");
    delete cfg.name;
    assert(Object.keys(cfg).join(",") == "host", "keys");
    cfg.port = 8080;
    assert(cfg.port == 8080 && "port" in cfg, "set again");
    print("done.");
}
